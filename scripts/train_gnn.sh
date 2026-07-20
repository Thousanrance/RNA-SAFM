#!/bin/bash
# Schedule execution of many runs
# Run from root folder with: bash scripts/train_gnn.sh

export CUDA_VISIBLE_DEVICES=0
python src/train_gnn.py
