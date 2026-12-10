#!/usr/bin/env bash
uv venv venv --python 3.12
source venv/bin/activate
uv pip install -r "$PWD/pt2Topte/requirements.txt"
python -c "import torch; from torch._C import ExtraFilesMap; print(torch.__version__, type(ExtraFilesMap())); break"
#python helper/createptTwo.py
