# Fair GPU Inference Latency Methodology
## Timing Protocol
Because PyTorch launches CUDA kernels asynchronously, naive wall-clock timing measures only Python dispatch overhead.
Every run calls benchmark_gpu_inference() with batch size 1, model.eval(), and torch.inference_mode().
We execute 10 warm-up forward passes to initialize cuDNN kernels, then measure 50 timed passes with explicit torch.cuda.synchronize() before and after each pass.

## Reporting and Comparability
We report median latency in milliseconds (latency_ms) and peak allocated GPU memory in megabytes (peak_memory_mb) on an NVIDIA Tesla T4.
Cross-device latency comparisons (e.g., Tesla T4 vs CPU) are flagged as invalid by compare_runs().
