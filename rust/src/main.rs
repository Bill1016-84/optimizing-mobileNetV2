//! rose-infer: run the exported rose leaf ONNX models from Rust.
//!
//! Three commands, all on the CPU with ONNX Runtime:
//!   predict  classify image files
//!   eval     classify one split of a split.json and print the same metrics as the Python code
//!   bench    time the forward pass, and optionally the whole path from file to class

mod preprocess;

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ort::environment::Environment;
use ort::session::builder::AutoDevicePolicy;
use ort::session::Session;
use ort::value::TensorRef;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "\
rose-infer: run the exported rose leaf ONNX models (CPU, ONNX Runtime).

Usage:
  rose-infer predict --model MODEL.onnx [--split-json FILE] [--threads N] IMAGE...
  rose-infer eval    --model MODEL.onnx [--split-json FILE] [--split test] [--root DIR] [--out FILE.csv]
                     [--threads N]
  rose-infer bench   --model MODEL.onnx [--threads 1] [--runs 100] [--warmup 10] [--image IMAGE]
                     [--out FILE.csv]

Options:
  --model       ONNX file written by Modules.export_onnx, Modules.quantize_int8 or Modules.qat.
  --split-json  split.json of the training run; gives the class names (predict) and the image list (eval).
                Default: split.json in the folder of the model.
  --split       eval: which images to use: train, val or test (default test).
  --root        eval: dataset folder, if it is not where split.json says.
  --out         eval: write one row per image (path, true, pred, scores). bench: append one row of results.
  --threads     CPU threads inside ONNX Runtime (default 1, closer to a low-end phone).
  --runs        bench: timed runs (default 100).
  --warmup      bench: untimed runs first (default 10).
  --image       bench: also time reading, decoding and preprocessing this image.

Images that are not already at the model's input size are flattened onto black and resized first, like
Modules.resize_images does.";

// ------------------------------------------------------------------ arguments

/// Command line split into `--name value` options and the remaining positional arguments.
struct Args {
    options: HashMap<String, String>,
    positional: Vec<String>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Self> {
        let (mut options, mut positional) = (HashMap::new(), Vec::new());
        let mut it = raw.iter();
        while let Some(arg) = it.next() {
            match arg.strip_prefix("--") {
                Some(name) => {
                    let value = it.next().ok_or_else(|| format!("--{name} needs a value"))?;
                    options.insert(name.to_string(), value.clone());
                }
                None => positional.push(arg.clone()),
            }
        }
        Ok(Self { options, positional })
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.options.get(name).map(String::as_str)
    }

    fn required(&self, name: &str) -> Result<&str> {
        self.get(name).ok_or_else(|| format!("--{name} is required").into())
    }

    fn number(&self, name: &str, default: usize) -> Result<usize> {
        match self.get(name) {
            Some(text) => text.parse().map_err(|_| format!("--{name} must be a whole number, got '{text}'").into()),
            None => Ok(default),
        }
    }

    /// Fail on options the command does not know, so a typo is not silently ignored.
    fn allow(&self, names: &[&str]) -> Result<()> {
        match self.options.keys().find(|k| !names.contains(&k.as_str())) {
            Some(unknown) => Err(format!("unknown option --{unknown}").into()),
            None => Ok(()),
        }
    }
}

// ------------------------------------------------------------------ model

/// A loaded ONNX model with one image input and one score output.
struct Model {
    session: Session,
    input: String,
    output: String,
    /// Input side length in pixels, read from the model.
    size: usize,
}

impl Model {
    fn load(env: &Environment, path: &str, threads: usize) -> Result<Self> {
        // The crate's default picks an accelerator automatically, which on macOS is always CoreML: the scores
        // then differ from the Python CPU run and the timing is not a CPU timing. Stay on the CPU.
        let session = Session::builder(env)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| e.to_string())?
            .with_intra_threads(threads)
            .map_err(|e| e.to_string())?
            .commit_from_file(path)
            .map_err(|e| format!("cannot load {path}: {e}"))?;
        let input = session.inputs().first().ok_or("the model has no input")?;
        let shape = input.dtype().tensor_shape().ok_or("the model input is not a tensor")?;
        if shape.len() != 4 || shape[1] != 3 || shape[2] <= 0 || shape[2] != shape[3] {
            return Err(format!("expected an input of shape [1, 3, S, S], found {:?}", &shape[..]).into());
        }
        let size = shape[2] as usize;
        let input = input.name().to_string();
        let output = session.outputs().first().ok_or("the model has no output")?.name().to_string();
        Ok(Self { session, input, output, size })
    }

    /// Run one prepared image (3 * size * size values, channels first) and return the class scores.
    fn scores(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        let tensor = TensorRef::from_array_view(([1, 3, self.size, self.size], input))?;
        let outputs = self.session.run(ort::inputs![self.input.as_str() => tensor])?;
        let (_, scores) = outputs[self.output.as_str()].try_extract_tensor::<f32>()?;
        Ok(scores.to_vec())
    }
}

/// Read and decode an image. The format comes from the file content, not the extension: the raw dataset
/// stores PNG data under .jpg names.
fn load_image(path: &Path) -> Result<image::DynamicImage> {
    let reader = image::ImageReader::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    Ok(reader.with_guessed_format()?.decode().map_err(|e| format!("cannot decode {}: {e}", path.display()))?)
}

fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in values.iter().enumerate() {
        if *v > values[best] {
            best = i;
        }
    }
    best
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let top = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f32 = exp.iter().sum();
    exp.iter().map(|e| e / total).collect()
}

// ------------------------------------------------------------------ split.json

fn read_split(args: &Args, model_path: &str) -> Result<(PathBuf, serde_json::Value)> {
    let path = match args.get("split-json") {
        Some(p) => PathBuf::from(p),
        None => Path::new(model_path).with_file_name("split.json"),
    };
    let text = fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok((path, serde_json::from_str(&text)?))
}

fn class_names(split: &serde_json::Value) -> Result<Vec<String>> {
    let classes = split["classes"].as_array().ok_or("split.json has no 'classes' list")?;
    Ok(classes.iter().filter_map(|c| c.as_str().map(String::from)).collect())
}

// ------------------------------------------------------------------ metrics

/// Accuracy, Macro-F1 and per-class precision and recall, computed like `classification_metrics` in
/// Modules/training.py. `matrix[t][p]` counts images of true class t predicted as p.
struct Metrics {
    accuracy: f64,
    macro_f1: f64,
    precision: Vec<f64>,
    recall: Vec<f64>,
    matrix: Vec<Vec<u64>>,
}

fn ratio(top: f64, bottom: f64) -> f64 {
    if bottom > 0.0 {
        top / bottom
    } else {
        0.0
    }
}

fn metrics(truth: &[usize], predicted: &[usize], classes: usize) -> Metrics {
    let mut matrix = vec![vec![0u64; classes]; classes];
    for (t, p) in truth.iter().zip(predicted) {
        matrix[*t][*p] += 1;
    }
    let (mut precision, mut recall, mut f1_sum, mut correct) = (Vec::new(), Vec::new(), 0.0, 0u64);
    for c in 0..classes {
        let hit = matrix[c][c] as f64;
        let support: u64 = matrix[c].iter().sum();
        let predicted_as: u64 = matrix.iter().map(|row| row[c]).sum();
        let (p, r) = (ratio(hit, predicted_as as f64), ratio(hit, support as f64));
        f1_sum += ratio(2.0 * p * r, p + r);
        correct += matrix[c][c];
        precision.push(p);
        recall.push(r);
    }
    Metrics {
        accuracy: ratio(correct as f64, truth.len() as f64),
        macro_f1: f1_sum / classes as f64,
        precision,
        recall,
        matrix,
    }
}

// ------------------------------------------------------------------ commands

fn predict(env: &Environment, args: &Args) -> Result<()> {
    args.allow(&["model", "split-json", "threads"])?;
    let model_path = args.required("model")?;
    if args.positional.is_empty() {
        return Err("predict needs at least one image file".into());
    }
    let mut model = Model::load(env, model_path, args.number("threads", 1)?)?;
    // Class names are optional here: without a split.json the class index is printed.
    let classes = match read_split(args, model_path) {
        Ok((_, split)) => class_names(&split)?,
        Err(e) if args.get("split-json").is_some() => return Err(e),
        Err(_) => Vec::new(),
    };
    for file in &args.positional {
        let input = preprocess::prepare(&load_image(Path::new(file))?, model.size);
        let probabilities = softmax(&model.scores(&input)?);
        let best = argmax(&probabilities);
        let name = classes.get(best).cloned().unwrap_or_else(|| format!("class {best}"));
        println!("{file}: {name} ({:.1}%)", probabilities[best] * 100.0);
    }
    Ok(())
}

fn eval(env: &Environment, args: &Args) -> Result<()> {
    args.allow(&["model", "split-json", "split", "root", "out", "threads"])?;
    let model_path = args.required("model")?;
    let subset = args.get("split").unwrap_or("test");
    let (split_path, split) = read_split(args, model_path)?;
    let classes = class_names(&split)?;
    let root = match args.get("root") {
        Some(r) => PathBuf::from(r),
        None => PathBuf::from(split["root"].as_str().ok_or("split.json has no 'root'; pass --root")?),
    };
    let items: Vec<(String, usize)> = split["items"]
        .as_array()
        .ok_or("split.json has no 'items' list")?
        .iter()
        .filter(|it| it["split"].as_str() == Some(subset))
        .filter_map(|it| Some((it["path"].as_str()?.to_string(), it["label"].as_u64()? as usize)))
        .collect();
    if items.is_empty() {
        return Err(format!("no '{subset}' images in {}", split_path.display()).into());
    }

    let mut model = Model::load(env, model_path, args.number("threads", 1)?)?;
    let mut out = match args.get("out") {
        Some(path) => {
            let mut file = fs::File::create(path)?;
            let scores: Vec<String> = classes.iter().map(|c| format!("score_{c}")).collect();
            writeln!(file, "path,true,pred,{}", scores.join(","))?;
            Some(file)
        }
        None => None,
    };
    let (mut truth, mut predicted) = (Vec::new(), Vec::new());
    for (rel, label) in &items {
        let input = preprocess::prepare(&load_image(&root.join(rel))?, model.size);
        let scores = model.scores(&input)?;
        let best = argmax(&scores);
        if let Some(file) = out.as_mut() {
            let text: Vec<String> = scores.iter().map(|s| format!("{s:.6}")).collect();
            writeln!(file, "\"{rel}\",{},{},{}", classes[*label], classes[best], text.join(","))?;
        }
        truth.push(*label);
        predicted.push(best);
    }

    let m = metrics(&truth, &predicted, classes.len());
    println!("{subset}: {} images from {}", items.len(), root.display());
    println!("macro_f1  {:.4}", m.macro_f1);
    println!("accuracy  {:.4}", m.accuracy);
    for (c, name) in classes.iter().enumerate() {
        println!("{name}: precision {:.4}  recall {:.4}", m.precision[c], m.recall[c]);
    }
    println!("confusion_matrix (rows true, columns predicted) {:?}", m.matrix);
    if let Some(path) = args.get("out") {
        println!("Saved {path}");
    }
    Ok(())
}

/// Resident memory of this process in MB (the same quantity as psutil's rss in Modules/benchmark.py).
fn memory_mb() -> f64 {
    memory_stats::memory_stats().map(|m| m.physical_mem as f64 / 1e6).unwrap_or(f64::NAN)
}

/// Median, 95th percentile (linear interpolation, like numpy), mean and maximum of a list of times.
fn summarize(times: &[f64]) -> (f64, f64, f64, f64) {
    let mut sorted = times.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| {
        let pos = q * (sorted.len() - 1) as f64;
        let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    };
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    (at(0.5), at(0.95), mean, sorted[sorted.len() - 1])
}

/// Pseudo-random values in roughly the range of a normalized image; the speed does not depend on them.
fn random_input(len: usize) -> Vec<f32> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 * 4.0 - 2.0
        })
        .collect()
}

fn bench(env: &Environment, args: &Args) -> Result<()> {
    args.allow(&["model", "threads", "runs", "warmup", "image", "out"])?;
    let model_path = args.required("model")?;
    let (threads, runs, warmup) = (args.number("threads", 1)?, args.number("runs", 100)?, args.number("warmup", 10)?);
    if runs == 0 {
        return Err("--runs must be at least 1".into());
    }

    let before = memory_mb(); // taken before loading, so only the model and its buffers are counted
    let mut model = Model::load(env, model_path, threads)?;
    let input = random_input(3 * model.size * model.size);
    let mut forward = Vec::with_capacity(runs);
    for i in 0..warmup + runs {
        let start = Instant::now();
        model.scores(&input)?;
        if i >= warmup {
            forward.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let added = memory_mb() - before;
    let (median, p95, mean, max) = summarize(&forward);
    let file_mb = fs::metadata(model_path)?.len() as f64 / 1e6;

    println!("model      {model_path}");
    println!("img_size   {}", model.size);
    println!("threads    {threads}");
    println!("runs       {runs}");
    println!("file_mb    {file_mb:.2}");
    println!("memory_mb  {added:.1}");
    println!("mean_ms    {mean:.2}");
    println!("median_ms  {median:.2}");
    println!("p95_ms     {p95:.2}");
    println!("max_ms     {max:.2}");

    // Optional: the whole path for one image file, timed step by step.
    let mut steps = [f64::NAN; 4];
    if let Some(image_path) = args.get("image") {
        let path = Path::new(image_path);
        let (mut decode, mut prepare, mut infer, mut total) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..warmup + runs {
            let t0 = Instant::now();
            let img = load_image(path)?;
            let t1 = Instant::now();
            let input = preprocess::prepare(&img, model.size);
            let t2 = Instant::now();
            model.scores(&input)?;
            let t3 = Instant::now();
            if i >= warmup {
                decode.push((t1 - t0).as_secs_f64() * 1000.0);
                prepare.push((t2 - t1).as_secs_f64() * 1000.0);
                infer.push((t3 - t2).as_secs_f64() * 1000.0);
                total.push((t3 - t0).as_secs_f64() * 1000.0);
            }
        }
        steps = [summarize(&decode).0, summarize(&prepare).0, summarize(&infer).0, summarize(&total).0];
        println!("image      {image_path}");
        println!("read_decode_median_ms  {:.2}", steps[0]);
        println!("preprocess_median_ms   {:.2}", steps[1]);
        println!("forward_median_ms      {:.2}", steps[2]);
        println!("file_to_class_median_ms {:.2}", steps[3]);
        println!("memory_after_image_mb  {:.1}", memory_mb() - before);
    }

    if let Some(out) = args.get("out") {
        let new_file = !Path::new(out).exists();
        let mut file = fs::OpenOptions::new().create(true).append(true).open(out)?;
        if new_file {
            writeln!(
                file,
                "model,img_size,threads,runs,file_mb,memory_mb,mean_ms,median_ms,p95_ms,max_ms,image,\
                 read_decode_median_ms,preprocess_median_ms,forward_median_ms,file_to_class_median_ms"
            )?;
        }
        writeln!(
            file,
            "{model_path},{},{threads},{runs},{file_mb:.2},{added:.1},{mean:.2},{median:.2},{p95:.2},{max:.2},{},\
             {:.2},{:.2},{:.2},{:.2}",
            model.size,
            args.get("image").unwrap_or(""),
            steps[0],
            steps[1],
            steps[2],
            steps[3]
        )?;
    }
    Ok(())
}

fn run() -> Result<()> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let Some(command) = raw.first() else {
        println!("{USAGE}");
        return Ok(());
    };
    if matches!(command.as_str(), "-h" | "--help" | "help") {
        println!("{USAGE}");
        return Ok(());
    }
    let args = Args::parse(&raw[1..])?;
    let env = ort::init().with_name("rose-infer").build()?;
    match command.as_str() {
        "predict" => predict(&env, &args),
        "eval" => eval(&env, &args),
        "bench" => bench(&env, &args),
        other => Err(format!("unknown command '{other}'; run rose-infer --help").into()),
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_match_the_python_known_case() {
        // Same case as Test/test_training.py: 3 of class 0 (2 right), 2 of class 1 (both right).
        let m = metrics(&[0, 0, 0, 1, 1], &[0, 0, 1, 1, 1], 2);
        assert_eq!(m.matrix, vec![vec![2, 1], vec![0, 2]]);
        assert!((m.accuracy - 0.8).abs() < 1e-12);
        assert!((m.recall[0] - 2.0 / 3.0).abs() < 1e-12 && (m.precision[1] - 2.0 / 3.0).abs() < 1e-12);
        assert!((m.macro_f1 - 0.8).abs() < 1e-12);
    }

    #[test]
    fn a_class_that_never_appears_scores_zero() {
        let m = metrics(&[0, 0], &[0, 0], 2);
        assert_eq!((m.recall[1], m.precision[1]), (0.0, 0.0));
        assert!((m.macro_f1 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn softmax_and_argmax() {
        let p = softmax(&[1.0, 3.0]);
        assert!((p[0] + p[1] - 1.0).abs() < 1e-6 && p[1] > p[0]);
        assert_eq!(argmax(&[0.1, 0.7, 0.2]), 1);
    }

    #[test]
    fn summarize_uses_numpy_style_percentiles() {
        let (median, p95, mean, max) = summarize(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!((median, mean, max), (3.0, 3.0, 5.0));
        assert!((p95 - 4.8).abs() < 1e-12);
    }

    #[test]
    fn args_parse_options_and_positionals() {
        let raw: Vec<String> = ["--model", "m.onnx", "a.png", "b.png"].iter().map(|s| s.to_string()).collect();
        let args = Args::parse(&raw).unwrap();
        assert_eq!(args.get("model"), Some("m.onnx"));
        assert_eq!(args.positional, vec!["a.png", "b.png"]);
        assert!(args.allow(&["model"]).is_ok() && args.allow(&["threads"]).is_err());
        assert!(Args::parse(&["--model".to_string()]).is_err());
    }
}
