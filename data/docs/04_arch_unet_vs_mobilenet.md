# Architecture Trade-Offs: Compact U-Net vs MobileNetV2-UNet
## Compact U-Net
Uses standard 3x3 convolutions with BatchNorm and ReLU across 3 encoder stages, a bottleneck, and 3 decoder stages.
It has higher parameter count and heavier compute at 192x192 resolution, yielding strong fine-boundary detail at the cost of higher latency and peak VRAM.

## MobileNetV2-UNet
Replaces the encoder with a pretrained MobileNetV2 backbone built on inverted residual blocks and depthwise separable convolutions.
Depthwise separable convolutions dramatically cut FLOPs and latency, making MobileNetV2-UNet strong on the Dice-vs-latency Pareto frontier for edge deployment.
