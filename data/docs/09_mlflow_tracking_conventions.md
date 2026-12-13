# MLflow Tracking and Artifact Conventions
## Provenance Standards
All runs are logged under MLflow experiment oxford_pet_segmentation_v1 with hyperparameters, per-epoch validation Dice/IoU/loss curves, and final GPU inference metrics.
Each run also exports a schema-validated JSON RunRecord into data/runs/ so downstream Python analytics remain Git-diffable and independent of the MLflow server.
