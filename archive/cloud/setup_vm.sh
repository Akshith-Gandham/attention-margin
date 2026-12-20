#!/bin/bash
set -euo pipefail
sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip tmux
mkdir -p "$HOME/am" && cd "$HOME/am"
tar xzf "$HOME/am_src.tar.gz"
python3 -m venv .venv
. .venv/bin/activate
pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
pip install -r cloud/requirements-cloud.txt
pip install -e . --no-deps
python -c "import attnmargin, torch, cvxpy; print('ok', torch.__version__, cvxpy.__version__)"
