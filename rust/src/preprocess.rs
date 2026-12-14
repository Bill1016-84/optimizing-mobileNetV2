//! Image preprocessing that mirrors the Python pipeline, so the model sees the same numbers in both languages.
//!
//! Python prepares an image in two steps:
//!   1. `Modules/resize_images.py`: flatten the alpha channel onto black, resize to SIZE x SIZE with Lanczos.
//!   2. `Modules/training.py::eval_transform`: resize to SIZE * 256 / 224 (bilinear), centre crop SIZE,
//!      scale to 0-1, normalize with the ImageNet mean and standard deviation, channels first.
//!
//! The resize below follows Pillow's algorithm (separable convolution, horizontal pass then vertical pass,
//! 8-bit result after each pass, 22-bit fixed-point weights), because a different resize changes the scores.

use image::DynamicImage;

/// ImageNet normalization, as in `Modules/training.py`.
pub const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Number of fractional bits of Pillow's fixed-point resize weights for 8-bit images.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// An 8-bit RGB image, rows top to bottom, 3 bytes per pixel.
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Resampling filters, with the same definitions as Pillow.
#[derive(Clone, Copy)]
pub enum Filter {
    Bilinear,
    Lanczos,
}

impl Filter {
    /// Half-width of the filter in source pixels (before it is widened for downscaling).
    fn support(self) -> f64 {
        match self {
            Filter::Bilinear => 1.0,
            Filter::Lanczos => 3.0,
        }
    }

    /// Filter weight at distance `x` from the centre.
    fn weight(self, x: f64) -> f64 {
        match self {
            Filter::Bilinear => {
                let x = x.abs();
                if x < 1.0 {
                    1.0 - x
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.0)
                } else {
                    0.0
                }
            }
        }
    }
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

/// For every output position: the first source pixel it reads and its fixed-point weights.
fn coefficients(in_size: usize, out_size: usize, filter: Filter) -> Vec<(usize, Vec<i32>)> {
    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0); // widen the filter when shrinking, so no source pixel is skipped
    let support = filter.support() * filter_scale;
    let one = (1u32 << PRECISION_BITS) as f64;
    (0..out_size)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = ((center - support + 0.5) as i64).max(0) as usize;
            let last = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let weights: Vec<f64> =
                (first..last).map(|x| filter.weight((x as f64 - center + 0.5) / filter_scale)).collect();
            let total: f64 = weights.iter().sum();
            let fixed = weights
                .iter()
                .map(|w| {
                    let w = if total != 0.0 { w / total } else { *w };
                    (w * one + if w < 0.0 { -0.5 } else { 0.5 }) as i32
                })
                .collect();
            (first, fixed)
        })
        .collect()
}

fn clip8(sum: i32) -> u8 {
    (sum >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Resize to `width` x `height` the way `PIL.Image.resize` does for 8-bit images.
pub fn resize(src: &Rgb, width: usize, height: usize, filter: Filter) -> Rgb {
    let half = 1i32 << (PRECISION_BITS - 1);

    // Horizontal pass (skipped when the width does not change, as in Pillow).
    let (mid_width, mid) = if width == src.width {
        (src.width, std::borrow::Cow::Borrowed(&src.data))
    } else {
        let coeffs = coefficients(src.width, width, filter);
        let mut out = vec![0u8; width * src.height * 3];
        for y in 0..src.height {
            let row = &src.data[y * src.width * 3..(y + 1) * src.width * 3];
            for (x, (first, weights)) in coeffs.iter().enumerate() {
                let mut sum = [half; 3];
                for (k, w) in weights.iter().enumerate() {
                    let p = (first + k) * 3;
                    for c in 0..3 {
                        sum[c] += row[p + c] as i32 * w;
                    }
                }
                let o = (y * width + x) * 3;
                for c in 0..3 {
                    out[o + c] = clip8(sum[c]);
                }
            }
        }
        (width, std::borrow::Cow::Owned(out))
    };

    // Vertical pass.
    if height == src.height {
        return Rgb { width: mid_width, height, data: mid.into_owned() };
    }
    let coeffs = coefficients(src.height, height, filter);
    let mut out = vec![0u8; mid_width * height * 3];
    for (y, (first, weights)) in coeffs.iter().enumerate() {
        for x in 0..mid_width {
            let mut sum = [half; 3];
            for (k, w) in weights.iter().enumerate() {
                let p = ((first + k) * mid_width + x) * 3;
                for c in 0..3 {
                    sum[c] += mid[p + c] as i32 * w;
                }
            }
            let o = (y * mid_width + x) * 3;
            for c in 0..3 {
                out[o + c] = clip8(sum[c]);
            }
        }
    }
    Rgb { width: mid_width, height, data: out }
}

/// Convert a decoded image to 8-bit RGB. Images with an alpha channel are flattened onto black with the
/// rounding of `PIL.Image.alpha_composite`, as `resize_images.py` does; transparent pixels become black.
pub fn to_rgb(img: &DynamicImage) -> Rgb {
    let (width, height) = (img.width() as usize, img.height() as usize);
    if !img.color().has_alpha() {
        return Rgb { width, height, data: img.to_rgb8().into_raw() };
    }
    let rgba = img.to_rgba8();
    let mut data = Vec::with_capacity(width * height * 3);
    for px in rgba.pixels() {
        let alpha = px[3] as u32;
        for c in 0..3 {
            let t = px[c] as u32 * alpha * 128 + (0x80 << 7);
            data.push(((((t >> 8) + t) >> 8) >> 7) as u8);
        }
    }
    Rgb { width, height, data }
}

/// Turn a decoded image into the model input: `3 * size * size` values, channels first, normalized.
pub fn prepare(img: &DynamicImage, size: usize) -> Vec<f32> {
    let mut rgb = to_rgb(img);
    if (rgb.width, rgb.height) != (size, size) {
        rgb = resize(&rgb, size, size, Filter::Lanczos); // step 1, for images that were not pre-resized
    }
    // Step 2. Python rounds halves to the even number (round(11.5) == 12), so do the same here.
    let enlarged = (size as f64 * 256.0 / 224.0).round_ties_even() as usize;
    let big = resize(&rgb, enlarged, enlarged, Filter::Bilinear);
    let offset = ((enlarged - size) as f64 / 2.0).round_ties_even() as usize;

    let mut input = vec![0f32; 3 * size * size];
    for y in 0..size {
        for x in 0..size {
            let p = ((y + offset) * enlarged + x + offset) * 3;
            for c in 0..3 {
                input[c * size * size + y * size + x] = (big.data[p + c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
    }
    input
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(width: usize, height: usize, value: u8) -> Rgb {
        Rgb { width, height, data: vec![value; width * height * 3] }
    }

    #[test]
    fn resize_keeps_a_flat_image_flat() {
        for filter in [Filter::Bilinear, Filter::Lanczos] {
            let out = resize(&flat(160, 160, 77), 183, 183, filter);
            assert_eq!((out.width, out.height), (183, 183));
            assert!(out.data.iter().all(|&v| v == 77));
            let out = resize(&flat(1080, 1080, 200), 160, 160, filter);
            assert!(out.data.iter().all(|&v| v == 200));
        }
    }

    #[test]
    fn bilinear_upscale_of_two_pixels_matches_pillow() {
        // Image.new("L", (2, 1)) with pixels 0 and 255, resized to (4, 1) with BILINEAR, gives 0, 64, 191, 255.
        let src = Rgb { width: 2, height: 1, data: vec![0, 0, 0, 255, 255, 255] };
        let out = resize(&src, 4, 1, Filter::Bilinear);
        let first_channel: Vec<u8> = out.data.chunks(3).map(|p| p[0]).collect();
        assert_eq!(first_channel, vec![0, 64, 191, 255]);
    }

    #[test]
    fn prepare_normalizes_and_orders_channels() {
        let mut img = image::RgbImage::new(160, 160);
        for px in img.pixels_mut() {
            *px = image::Rgb([255, 0, 128]);
        }
        let input = prepare(&DynamicImage::ImageRgb8(img), 160);
        assert_eq!(input.len(), 3 * 160 * 160);
        let plane = 160 * 160;
        assert!((input[0] - (1.0 - MEAN[0]) / STD[0]).abs() < 1e-6);
        assert!((input[plane] - (0.0 - MEAN[1]) / STD[1]).abs() < 1e-6);
        assert!((input[2 * plane] - (128.0 / 255.0 - MEAN[2]) / STD[2]).abs() < 1e-6);
    }

    #[test]
    fn transparent_pixels_become_black() {
        let mut img = image::RgbaImage::new(2, 1);
        img.put_pixel(0, 0, image::Rgba([200, 100, 50, 0]));
        img.put_pixel(1, 0, image::Rgba([200, 100, 50, 255]));
        let rgb = to_rgb(&DynamicImage::ImageRgba8(img));
        assert_eq!(rgb.data, vec![0, 0, 0, 200, 100, 50]);
    }
}
