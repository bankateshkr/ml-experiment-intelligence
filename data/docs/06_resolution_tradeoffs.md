# Input Resolution Trade-Offs (128x128 vs 192x192)
## Quality vs Compute Scaling
Increasing spatial resolution from 128x128 to 192x192 increases pixel count by 2.25x.
Higher resolution preserves finer pet fur and border contours, improving Dice and Mean IoU, but increases activation memory (peak_memory_mb) and inference latency roughly proportionally to spatial area.
