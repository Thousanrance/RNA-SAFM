#!/bin/bash
# Schedule execution of many runs
# Run from root folder with: bash scripts/train_rbpfm.sh

export CUDA_VISIBLE_DEVICES=0,1,2,3
python src/train_rbpfm.py