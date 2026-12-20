#!/bin/bash
#SBATCH --job-name=attn-bootstrap
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
set -eo pipefail
cd "${1:-/scratch/$USER/attention-margin-sprint}"
module load mamba/latest
mamba create -y --prefix "$PWD/env" -c conda-forge python=3.12 pip
"$PWD/env/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
"$PWD/env/bin/python" -m pip install -e "$PWD/repo" 'transformers<5' huggingface_hub pyarrow
"$PWD/env/bin/python" -c 'import torch, scipy, cvxpy, transformers, pyarrow; print(torch.__version__)'
