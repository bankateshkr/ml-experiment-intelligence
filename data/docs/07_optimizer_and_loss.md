# Optimizer and Loss Configuration
## Training Setup
All 5 benchmark runs use AdamW with default betas (0.9, 0.999) and Binary Cross-Entropy with Logits Loss (BCEWithLogitsLoss).
Using BCEWithLogitsLoss combines sigmoid and BCE into a single numerically stable operation using the log-sum-exp trick.
