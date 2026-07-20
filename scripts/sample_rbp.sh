#!/bin/bash
# Run from root folder with: bash scripts/sample_rbpfm.sh


protein_pt="path/to/sample_protein_records(esm2_t33_650M_UR50D).pt"
rnalm_ckpt="path/to/stage2.ckpt"
rbpfm_ckpt="path/to/stage3.ckpt"

export CUDA_VISIBLE_DEVICES=0
python src/sample/sample_rbpfm.py \
    --protein_pt $protein_pt \
    --pro_emb_key "pro_avg_emb" \
    --rbpfm_ckpt $rbpfm_ckpt \
    --rnalm_ckpt $rnalm_ckpt \
    --rna_min_len 15 \
    --rna_max_len 128 \
    --num_samples_per_protein 100 \
    --max_resample_attempts 5 \
    --device cuda \
    --reference_binding_score -2.0 \
    --cfg_scale 1.5 \
    --skip_global_similarity \
    --forbidden_tokens "N" \
