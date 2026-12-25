# RNA-SAFM

## Description

This is the code repository for the paper [RNA-SAFM](https://openreview.net/forum?id=DttsWpmAXw or https://doi.org/10.1145/3862868.3871621).

## Installation

#### Pip

```bash
# clone project
git clone https://github.com/Thousanrance/RNA-SAFM.git
cd RNA-SAFM

# [OPTIONAL] create conda environment
conda create -n rnasafm python=3.10.9
conda activate rnasafm

# install pytorch according to instructions
# https://pytorch.org/get-started/

# install requirements
pip install -r requirements.txt
```

#### Conda

```bash
# clone project
git clone https://github.com/Thousanrance/RNA-SAFM.git
cd RNA-SAFM

# create conda environment and install dependencies
conda env create -f environment.yaml -n rnasafm

# activate conda environment
conda activate rnasafm
```

## Data and Checkpoints

Please download the [data](https://huggingface.co/datasets/thousanrance/RNA-SAFM-dataset) and [checkpoint](https://huggingface.co/datasets/thousanrance/RNA-SAFM) files from Hugging Face. (These two links are currently unavailable as the corresponding repositories are set to private. We will release them publicly upon formal publication of the manuscript. We apologize and kindly ask for understanding.)

## How to generate

```
cd path/to/RNA-SAFM
bash scripts/sample_rbp.sh
```

Please use `./utils/construct_sample_records_for_selected_proteins/construct_sample_records_for_zero-shot_proteins.py` to construct input for sample.

## How to train

We use [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) to build and train our model. Please refer to it to run training experiments. All configs are provided in configs/.

## Citation Information

If you find this repository useful for your research, please consider citing our paper:
```
@inproceedings{
  xiao2027rnasafm,
  title={RNA-SAFM: Local Structure-Aware De novo Design of Protein-targeted RNA Binder},
  author={Zhenran Xiao, Yichong Li, Gufeng Yu, Letian Chen, Jianyi Yang, Yang Yang},
  booktitle={Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27), August 01--05, 2027, San Jose, CA, USA},
  year={2027},
  url={https://doi.org/10.1145/3862868.3871621}
}
```


