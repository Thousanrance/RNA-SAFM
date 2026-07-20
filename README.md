# RNA-SAFM

## Description

This is the code repository for the paper [RNA-SAFM](link for paper).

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

Please download the data and checkpoint files from [Google Drive]().

## How to generate

```
cd path/to/RNA-SAFM
bash scripts/sample_rbp.sh
```

Please use `./utils/construct_sample_records_for_selected_proteins/construct_sample_records_for_zero-shot_proteins.py` to construct input for sample.

## How to train

We use [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) to build and train our model. Please refer to it to run training experiments. All configs are provided in configs/.


