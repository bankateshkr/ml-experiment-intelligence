"""Generate 12 curated technical Markdown docs in data/docs/ for the FAISS RAG layer."""
from pathlib import Path

DOCS = {
    "01_benchmark_protocol.md": """# Oxford-IIIT Pet Segmentation Benchmark Protocol
## Dataset and Split
We evaluate binary foreground semantic segmentation on the public Oxford-IIIT Pet dataset downloaded via torchvision.
To keep Colab T4 reproduction under 25 minutes across 5 runs, we fix deterministic subsets: 1,200 images from trainval for training and 300 images from test for validation, with random seed 42.

## Mask Preprocessing
Raw Oxford-IIIT Pet trimaps encode 1=Pet, 2=Background, and 3=Border. We map Pet and Border (1 or 3) to foreground (1.0) and Background (2) to 0.0.
RGB images use BILINEAR interpolation during resizing, while segmentation masks strictly use NEAREST neighbor interpolation to prevent fractional class artifacts along object boundaries.
""",
    "02_latency_methodology.md": """# Fair GPU Inference Latency Methodology
## Timing Protocol
Because PyTorch launches CUDA kernels asynchronously, naive wall-clock timing measures only Python dispatch overhead.
Every run calls benchmark_gpu_inference() with batch size 1, model.eval(), and torch.inference_mode().
We execute 10 warm-up forward passes to initialize cuDNN kernels, then measure 50 timed passes with explicit torch.cuda.synchronize() before and after each pass.

## Reporting and Comparability
We report median latency in milliseconds (latency_ms) and peak allocated GPU memory in megabytes (peak_memory_mb) on an NVIDIA Tesla T4.
Cross-device latency comparisons (e.g., Tesla T4 vs CPU) are flagged as invalid by compare_runs().
""",
    "03_run_notes_lr1e2_regression.md": """# Run Post-Mortem: petseg-unet-128-lr1e2 Regression
## Observation
Run petseg-unet-128-lr1e2 kept architecture (compact_unet), input_size (128), batch_size (32), epochs (6), and seed (42) identical to petseg-unet-128-base, changing only AdamW learning rate from 1e-3 to 1e-2.
Validation loss oscillated sharply across epochs and final Dice dropped substantially compared to the baseline.

## Hypothesis and Follow-Up Test
A learning rate of 1e-2 with AdamW likely caused oversized gradient updates in the decoder skip-connection layers, preventing stable convergence.
Recommended controlled follow-up: test lr=3e-3 with linear warmup and cosine decay, or enable gradient clipping (max_norm=1.0), while keeping all other settings fixed.
""",
    "04_arch_unet_vs_mobilenet.md": """# Architecture Trade-Offs: Compact U-Net vs MobileNetV2-UNet
## Compact U-Net
Uses standard 3x3 convolutions with BatchNorm and ReLU across 3 encoder stages, a bottleneck, and 3 decoder stages.
It has higher parameter count and heavier compute at 192x192 resolution, yielding strong fine-boundary detail at the cost of higher latency and peak VRAM.

## MobileNetV2-UNet
Replaces the encoder with a pretrained MobileNetV2 backbone built on inverted residual blocks and depthwise separable convolutions.
Depthwise separable convolutions dramatically cut FLOPs and latency, making MobileNetV2-UNet strong on the Dice-vs-latency Pareto frontier for edge deployment.
""",
    "05_metric_definitions.md": """# Segmentation Metric Definitions
## Dice Coefficient and Mean IoU
Dice (pixel-level F1) is defined as 2*TP / (2*TP + FP + FN). Mean IoU (Jaccard Index) is defined as TP / (TP + FP + FN).
Both metrics range from 0.0 to 1.0, where higher is better.

## Why Not Pixel Accuracy?
In imbalanced segmentation tasks where background dominates the frame, a degenerate model predicting all-background can still score high pixel accuracy while achieving 0.0 Dice.
Dice and IoU penalize both false positives and false negatives directly.
""",
    "06_resolution_tradeoffs.md": """# Input Resolution Trade-Offs (128x128 vs 192x192)
## Quality vs Compute Scaling
Increasing spatial resolution from 128x128 to 192x192 increases pixel count by 2.25x.
Higher resolution preserves finer pet fur and border contours, improving Dice and Mean IoU, but increases activation memory (peak_memory_mb) and inference latency roughly proportionally to spatial area.
""",
    "07_optimizer_and_loss.md": """# Optimizer and Loss Configuration
## Training Setup
All 5 benchmark runs use AdamW with default betas (0.9, 0.999) and Binary Cross-Entropy with Logits Loss (BCEWithLogitsLoss).
Using BCEWithLogitsLoss combines sigmoid and BCE into a single numerically stable operation using the log-sum-exp trick.
""",
    "08_pareto_deployment_guide.md": """# Using Pareto Frontiers for Model Selection
## Multi-Objective Selection
A model run dominates another if it is at least as good on all objectives (higher Dice, lower latency) and strictly better on at least one.
Engineers should never deploy a dominated run; instead, select an operating point on the Pareto frontier that satisfies the target latency SLA (for example, under 5 ms per image).
""",
    "09_mlflow_tracking_conventions.md": """# MLflow Tracking and Artifact Conventions
## Provenance Standards
All runs are logged under MLflow experiment oxford_pet_segmentation_v1 with hyperparameters, per-epoch validation Dice/IoU/loss curves, and final GPU inference metrics.
Each run also exports a schema-validated JSON RunRecord into data/runs/ so downstream Python analytics remain Git-diffable and independent of the MLflow server.
""",
    "10_single_seed_variance_caveat.md": """# Statistical Caveat: Single-Seed Benchmark
## Limitations of Seed 42
The initial 5-run benchmark uses a single fixed random seed (seed=42) to keep Colab compute fast.
Small Dice differences under 0.005 between two runs may fall within single-seed variance; multi-seed repeats (e.g., seeds 42, 43, 44) are required before claiming statistically significant gains.
""",
    "11_data_validation_policy.md": """# Run Record Data Validation Policy
## Strict Contracts
Pydantic RunRecord enforces bounds: Dice and Mean IoU must lie in [0.0, 1.0], and latency_ms, peak_memory_mb, and params_m must be non-negative.
Missing metrics are stored as null and quarantined into an excluded list rather than replaced with 0.0 or -1.
""",
    "12_known_limitations_and_scope.md": """# Known Limitations and Out-of-Scope Features
## Explicit Non-Goals
This benchmark evaluates FP32 PyTorch inference on an NVIDIA Tesla T4 GPU only.
It does NOT include TensorRT INT8 quantization, NVIDIA A100 benchmarks, multi-GPU distributed training, or proprietary semiconductor wafer data.
Questions about INT8 TensorRT throughput or A100 latencies on these runs cannot be answered from this corpus and should trigger abstention.
""",
}

docs_dir = Path("data/docs")
docs_dir.mkdir(parents=True, exist_ok=True)
for filename, content in DOCS.items():
    (docs_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")

print(f"Created {len(DOCS)} curated Markdown docs in {docs_dir}/")