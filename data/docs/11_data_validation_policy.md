# Run Record Data Validation Policy
## Strict Contracts
Pydantic RunRecord enforces bounds: Dice and Mean IoU must lie in [0.0, 1.0], and latency_ms, peak_memory_mb, and params_m must be non-negative.
Missing metrics are stored as null and quarantined into an excluded list rather than replaced with 0.0 or -1.
