#!/bin/bash
# Experiment 22: one-time setup on a Galvani login node (needs internet). Afterwards: bash exp22_submit.sh
#   - Python environment $WORK/venvs/q3 (as experiment 21's ~/venvs/q3 on TCML: python 3.10, torch 2.1.0+cu121,
#     transformers 4.51.3, peft 0.13.2)
#   - PRAG's official code in ~/PRAG at the commit of experiments 19-21, with our root_dir_path.py
#   - the models in $WORK/hf_cache: Qwen3-4B (8 GB), Qwen3-8B (16 GB), Qwen3-32B (66 GB); 14B only with "14b"
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
mkdir -p $WORK/exp22/logs $WORK/hf_cache $WORK/venvs
# uv's download cache on $WORK (torch alone is ~2.5 GB; $HOME may have a small quota); copy instead of hard links,
# which fail between $HOME and $WORK on Lustre
export UV_CACHE_DIR=$WORK/uv_cache UV_LINK_MODE=copy
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=$HOME/.local/bin:$PATH; }
if [ ! -x $WORK/venvs/q3/bin/python ]; then
  uv venv --python 3.10 $WORK/venvs/q3
  uv pip install --python $WORK/venvs/q3/bin/python torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
  uv pip install --python $WORK/venvs/q3/bin/python transformers==4.51.3 peft==0.13.2 "accelerate<1.0" \
     numpy==1.26.4 pandas==1.5.3 safetensors sentencepiece "huggingface_hub[cli]<1.0"
fi
if [ ! -d $HOME/PRAG ]; then
  git clone https://github.com/oneal2000/PRAG.git $HOME/PRAG
  git -C $HOME/PRAG checkout 43d7e143383040cbe16f800cd2139575f154184b
fi
cp $FV/prag_comparison/root_dir_path.py $HOME/PRAG/src/root_dir_path.py
# import check: PRAG's modules and ours (fails here, not in a job, if a package is missing)
(cd /tmp && $WORK/venvs/q3/bin/python -c "
import sys, os; sys.path[:0] = [os.path.expanduser('~/PRAG/src'), os.path.expanduser('~/function_vectors/prag_comparison')]
import torch, transformers, peft, utils, encode, prompt_template, encode_nopad, exp20_common
print('imports ok: torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)")
export HF_HOME=$WORK/hf_cache
models="Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-32B"; [ "${1:-}" = 14b ] && models=Qwen/Qwen3-14B
for m in $models; do $WORK/venvs/q3/bin/huggingface-cli download $m --exclude "*.pth" "original/*"; done
$WORK/venvs/q3/bin/python -c "
from transformers import AutoConfig
for m in '$models'.split():
    c = AutoConfig.from_pretrained(m); print(m, c.num_hidden_layers, 'layers, hidden', c.hidden_size)"
echo "setup done"
