# Statistical Caveat: Single-Seed Benchmark
## Limitations of Seed 42
The initial 5-run benchmark uses a single fixed random seed (seed=42) to keep Colab compute fast.
Small Dice differences under 0.005 between two runs may fall within single-seed variance; multi-seed repeats (e.g., seeds 42, 43, 44) are required before claiming statistically significant gains.
