# Segmentation Metric Definitions
## Dice Coefficient and Mean IoU
Dice (pixel-level F1) is defined as 2*TP / (2*TP + FP + FN). Mean IoU (Jaccard Index) is defined as TP / (TP + FP + FN).
Both metrics range from 0.0 to 1.0, where higher is better.

## Why Not Pixel Accuracy?
In imbalanced segmentation tasks where background dominates the frame, a degenerate model predicting all-background can still score high pixel accuracy while achieving 0.0 Dice.
Dice and IoU penalize both false positives and false negatives directly.
