#!/bin/bash
# Experiment 24: one-time download on a Galvani login node (needs internet): Mistral-7B-Instruct-v0.2 (about 15 GB,
# safetensors only) and the PISCO checkpoint (0.7 GB) into $WORK/hf_cache. Uses experiment 22's environment.
# If Mistral asks for a login (gated model): accept its terms on huggingface.co, then
#   $WORK/venvs/q3/bin/huggingface-cli login     and run this script again.
set -euo pipefail
: "${WORK:?}"
export HF_HOME=$WORK/hf_cache
mkdir -p $WORK/exp24/logs
H=$WORK/venvs/q3/bin/huggingface-cli
$H download mistralai/Mistral-7B-Instruct-v0.2 --exclude "*.bin"
$H download naver/pisco-mistral
$WORK/venvs/q3/bin/python -c "
import jinja2, peft, transformers
from transformers import AutoConfig, AutoTokenizer
c = AutoConfig.from_pretrained('naver/pisco-mistral', trust_remote_code=True)
t = AutoTokenizer.from_pretrained('mistralai/Mistral-7B-Instruct-v0.2')
print('ok: PISCO config', c.decoder_model_name, 'doc_max_length', c.doc_max_length, '| transformers', transformers.__version__, 'peft', peft.__version__)"
echo "setup done"
