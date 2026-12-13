# Oxford-IIIT Pet Segmentation Benchmark Protocol
## Dataset and Split
We evaluate binary foreground semantic segmentation on the public Oxford-IIIT Pet dataset downloaded via torchvision.
To keep Colab T4 reproduction under 25 minutes across 5 runs, we fix deterministic subsets: 1,200 images from trainval for training and 300 images from test for validation, with random seed 42.

## Mask Preprocessing
Raw Oxford-IIIT Pet trimaps encode 1=Pet, 2=Background, and 3=Border. We map Pet and Border (1 or 3) to foreground (1.0) and Background (2) to 0.0.
RGB images use BILINEAR interpolation during resizing, while segmentation masks strictly use NEAREST neighbor interpolation to prevent fractional class artifacts along object boundaries.
