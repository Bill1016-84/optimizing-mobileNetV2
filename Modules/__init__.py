"""Modules: the code of the project, one module per step of shrinking MobileNetV2 for rose blight on low-end devices.

Modules (run each with `python -m Modules.<module> --help`):
    resize_images     pre-resize the dataset once (RGBA flattened onto black, optional leaf crop)
    training          grouped train/val/test split, two-stage fine-tuning, one test evaluation
    analyze_failures  per-image predictions with confidence, brightness and sharpness
    quality_grid      picture grids of the lowest and highest quality scores, to check them by eye
    export_onnx       PyTorch model to ONNX, with a prediction-agreement check
    quantize_int8     post-training INT8 quantization of the ONNX model
    qat               quantization-aware training, then INT8
    benchmark         file size, parameters, memory and CPU latency
    summarize_runs    mean, std and range of test metrics over several runs
    simulate_limits   time an ONNX model under simulated phone limits (one core, CPU cap, memory cap; Windows)

This file is deliberately empty of imports: qat.py must set an environment variable before PyTorch loads.
"""
__version__ = "0.1.0"
