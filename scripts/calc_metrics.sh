#!/bin/bash
# Run from root folder with: bash scripts/calc_metrics.sh

protein_pt="path/to/sample_protein_records.pt"

generated_samples_csv="path/to/generated_samples.csv"


python src/metrics/calc_metrics.py \
    --generated_samples_csv $generated_samples_csv \
    --protein_pt $protein_pt \
    --skip_global_similarity