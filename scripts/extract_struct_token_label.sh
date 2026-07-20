#!/bin/bash
# Run from root folder with: bash scripts/extract_struct_token_label.sh

ntg_dataset_path="path/to/CoRPA/PRI30k/pretrain_gnn/ntg_dataset.pt"
pri30k_dataset_path="path/to/CoRPA/PRI30k/train_lm/PRI30k_dataset_wo_ntg.pt"
gnn_ckpt_path="path/to/logs/gnn_train/runs/timestamp/checkpoints/epoch_042.ckpt"

export CUDA_VISIBLE_DEVICES=1

python src/data/extract_struct_token_label/extract_struct_token_label.py \
--ntg-dataset-path $ntg_dataset_path \
--pri30k-dataset-path $pri30k_dataset_path \
--checkpoint-path $gnn_ckpt_path \
--device "cuda:0" \