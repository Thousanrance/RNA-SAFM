#!/bin/bash
# Run from root folder with: bash scripts/preprocess.sh

pri30k_dataset_path="path/to/CoRPA/PRI30k/train_lm/PRI30k_dataset_wo_ntg.pt"
ntg_dataset_path="path/to/CoRPA/PRI30k/pretrain_gnn/ntg_dataset.pt"

python src/data/preprocess/preprocess.py \
--output ${pri30k_dataset_path} \
--ntg-output ${ntg_dataset_path} \
--exclude-graphs \
