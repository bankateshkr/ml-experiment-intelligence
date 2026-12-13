# Run Post-Mortem: petseg-unet-128-lr1e2 Regression
## Observation
Run petseg-unet-128-lr1e2 kept architecture (compact_unet), input_size (128), batch_size (32), epochs (6), and seed (42) identical to petseg-unet-128-base, changing only AdamW learning rate from 1e-3 to 1e-2.
Validation loss oscillated sharply across epochs and final Dice dropped substantially compared to the baseline.

## Hypothesis and Follow-Up Test
A learning rate of 1e-2 with AdamW likely caused oversized gradient updates in the decoder skip-connection layers, preventing stable convergence.
Recommended controlled follow-up: test lr=3e-3 with linear warmup and cosine decay, or enable gradient clipping (max_norm=1.0), while keeping all other settings fixed.
