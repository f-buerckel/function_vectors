#!/bin/bash
# Experiments 32-36: one-time setup on a Galvani login node (needs internet, no GPU). Finished parts are skipped.
#   - the encoder half of the Qwen3-8B transcoders (48 GB; layer 18 whole) in $WORK/transcoders/qwen3-8b
#   - Doc-to-LoRA: code at a fixed commit in $WORK/doc-to-lora, environment $WORK/venvs/d2l, checkpoint (1.7 GB), and
#     Qwen3-4B-Instruct-2507 (8 GB) in $WORK/hf_cache
#   - SQuAD 1.1 (35 MB), PRAG's data_aug unpacked, and the data of experiment 35 for 8B and 4B
#   bash ~/function_vectors/prag_comparison/exp32to36_setup.sh
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors; S=$FV/prag_comparison; PY=$WORK/venvs/q3/bin/python
export HF_HOME=$WORK/hf_cache UV_CACHE_DIR=$WORK/uv_cache UV_LINK_MODE=copy PATH=$HOME/.local/bin:$PATH
for f in $PY $WORK/exp28/qwen3-8b/data/general_known.json $WORK/exp27/qwen3-4b/data/general_known.json \
         $WORK/exp30/qwen3-8b/inits/L1_s0/adapter_model.safetensors $WORK/exp30/qwen3-8b/lr/L1.json \
         $HOME/PRAG/offline/qwen3-8b/rank=2_alpha=32/base_weight/adapter_model.safetensors; do
  [ -e "$f" ] || { echo "missing $f (from an earlier experiment)"; exit 2; }
done
for m in Qwen3-8B Qwen3-4B; do [ -d $WORK/hf_cache/hub/models--Qwen--$m ] || { echo "$m not in $WORK/hf_cache"; exit 2; }; done
for e in exp32 exp33 exp34 exp35 exp36; do mkdir -p $WORK/$e/logs; done

echo "== data"
R=$WORK/exp35/raw; mkdir -p $R
for f in train dev; do
  [ -f $R/$f-v1.1.json ] || { curl -sSfL -o $R/$f.part https://rajpurkar.github.io/SQuAD-explorer/dataset/$f-v1.1.json; mv $R/$f.part $R/$f-v1.1.json; }
done
POP=$HOME/PRAG/data_aug/popqa/qwen2.5-1.5b-instruct/total.json
[ -f $POP ] || tar -xzf $HOME/PRAG/data_aug.tar.gz -C $HOME/PRAG
$PY $S/exp35_prepare.py --squad $R/dev-v1.1.json --popqa $POP --base $WORK/exp28/qwen3-8b/data --name qwen3-8b --out $WORK/exp35/qwen3-8b/data
$PY $S/exp35_prepare.py --squad $R/dev-v1.1.json --popqa $POP --base $WORK/exp27/qwen3-4b/data --name qwen3-4b --out $WORK/exp36/qwen3-4b/new
D=$WORK/exp36/qwen3-4b/data; mkdir -p $D
for f in wiki2026 heldout unasked general_known smoke protect; do cp $WORK/exp27/qwen3-4b/data/$f.json $D/; done
for f in pop squad; do cp $WORK/exp36/qwen3-4b/new/$f.json $D/; done

echo "== transcoders"
$PY $S/exp32_fetch.py --out $WORK/transcoders/qwen3-8b

echo "== Doc-to-LoRA"
G=$WORK/doc-to-lora
[ -d $G ] || git clone https://github.com/SakanaAI/doc-to-lora $G
git -C $G checkout -q baa85db4d5df9b29d618af432d6ebf28b3ad5a29
if [ ! -f $WORK/venvs/d2l/ready ]; then
  uv venv --clear --python 3.10 $WORK/venvs/d2l; I="uv pip install --python $WORK/venvs/d2l/bin/python"
  $I torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  $I transformers==4.51.3 tokenizers==0.21.0 peft==0.15.2 accelerate==1.6.0 datasets==3.6.0 bitsandbytes==0.46.1 einops==0.8.1 \
     jaxtyping==0.3.2 opt-einsum pyyaml "numpy<2.3"
  $I https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
  (cd $G && PYTHONPATH=$G/src $WORK/venvs/d2l/bin/python -c "import flash_attn; from ctx_to_lora.modeling.hypernet import ModulatedPretrainedModel; print('Doc-to-LoRA imports ok')")
  touch $WORK/venvs/d2l/ready
fi
D2L=$WORK/venvs/d2l/bin/python   # setuptools: needed by triton on a GPU node, not installed by the packages above
$D2L -c "import setuptools" 2>/dev/null || uv pip install --python $D2L "setuptools<81"
$D2L -c "import setuptools, triton.runtime.build, triton.backends.nvidia.driver, bitsandbytes; print('triton and bitsandbytes import ok')"
H=$WORK/venvs/q3/bin/huggingface-cli
$H download SakanaAI/doc-to-lora --include "qwen_4b_d2l/*" --local-dir $WORK/exp33/ckpt
$H download Qwen/Qwen3-4B-Instruct-2507
echo "setup done"
