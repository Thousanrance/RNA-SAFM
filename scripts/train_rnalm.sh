#!/bin/bash
# Schedule execution of many runs
# Run from root folder with: bash scripts/train_rnalm.sh

export CUDA_VISIBLE_DEVICES=1,2,3,4
python src/train_rnalm.py
