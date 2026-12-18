"""Experiment 30: LoRA starting weights (PEFT's default initialisation: A random, B zero), one per LoRA kind and seed,
made as exp22_run.py's `base` (PRAG's starting weights): torch.manual_seed, get_peft_model, save_pretrained.
  CG  PRAG's LoRA: rank 2, alpha 32, down/gate/up_proj in all 36 layers          (3,538,944 numbers on Qwen3-8B)
  L1  rank 1, alpha 16 (alpha/rank 16 as PRAG), o_proj in all 36 layers          (294,912)
  L2  PRAG's modules and rank (2, alpha 32), only layers 9, 18, 27               (294,912)
Torch seed 42 for training seed 0 (as PRAG's), s for seed s >= 1. CG seed 0 is not made here: it is experiment 28's CG
(PRAG's starting weights, ~/PRAG/offline/qwen3-8b/rank=2_alpha=32/base_weight).
Usage: python exp30_init.py --model Qwen/Qwen3-8B --kind L1 --seed 0 --out <dir>"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM
from peft import TaskType, get_peft_model, LoraConfig
from safetensors.torch import load_file

MLP = ["down_proj", "gate_proj", "up_proj"]
KINDS = {"CG": dict(r=2, lora_alpha=32, target_modules=MLP),
         "L1": dict(r=1, lora_alpha=16, target_modules=["o_proj"]),
         "L2": dict(r=2, lora_alpha=32, target_modules=MLP, layers_to_transform=[9, 18, 27])}
EXPECT = {"CG": 3538944, "L1": 294912, "L2": 294912}   # Qwen3-8B
p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--kind", required=True, choices=list(KINDS))
p.add_argument("--seed", type=int, required=True); p.add_argument("--out", required=True)
a = p.parse_args()
if os.path.exists(os.path.join(a.out, "adapter_model.safetensors")):
    print("exists:", a.out); sys.exit(0)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
torch.manual_seed(42 if a.seed == 0 else a.seed)
model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, lora_dropout=0, **KINDS[a.kind]))
model.save_pretrained(a.out)
from exp20_common import check_lora_keys
check_lora_keys(a.out)
w = load_file(os.path.join(a.out, "adapter_model.safetensors"))
n = sum(v.numel() for v in w.values())
nb = sum(v.abs().sum().item() for k, v in w.items() if "lora_B" in k)
print(f"{a.kind} seed {a.seed}: {a.out} | {n} numbers, {len(w)} tensors, {sorted({str(v.dtype) for v in w.values()})}, "
      f"|B| sum {nb}, checksum {round(sum(v.double().abs().sum().item() for v in w.values()), 4)}", flush=True)
if a.model == "Qwen/Qwen3-8B": assert n == EXPECT[a.kind], (n, EXPECT[a.kind])
assert nb == 0, "B not zero at the start"
