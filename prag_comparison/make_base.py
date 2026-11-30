"""Creates the shared LoRA starting weights (offline/<model>/rank=R_alpha=A/base_weight under ROOT_DIR, i.e. PRAG_ROOT)
before PRAG's official encode.py runs, with a chosen seed. encode.py always uses seed 42 and, in the run that creates
the weights itself, saves unusable LoRAs (nested key names), so the weights are created here.
  --arm lora:       PRAG's LoRA: rank 2, alpha 32, gate/up/down_proj of all layers
  --arm small_lora: rank 1, alpha 16, down_proj of the 8 layers that carry our vectors (83,968 numbers)"""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from peft import TaskType, get_peft_model, LoraConfig
from safetensors.torch import load_file
from root_dir_path import ROOT_DIR
from utils import get_model

p = argparse.ArgumentParser()
p.add_argument("--arm", required=True, choices=["lora", "small_lora"])
p.add_argument("--seed", type=int, required=True)
a = p.parse_args()
cfg = dict(r=2, lora_alpha=32, target_modules=["down_proj", "gate_proj", "up_proj"]) if a.arm == "lora" else \
      dict(r=1, lora_alpha=16, target_modules=["down_proj"], layers_to_transform=[18, 20, 22, 23, 24, 25, 26, 27])
path = os.path.join(ROOT_DIR, "offline", "qwen2.5-1.5b-instruct", f"rank={cfg['r']}_alpha={cfg['lora_alpha']}", "base_weight")
if os.path.exists(os.path.join(path, "adapter_model.safetensors")):
    print("exists:", path); sys.exit(0)
model, _, _ = get_model("qwen2.5-1.5b-instruct")
torch.manual_seed(a.seed)
model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, lora_dropout=0, **cfg))
model.save_pretrained(path)
w = load_file(os.path.join(path, "adapter_model.safetensors"))
print(path, "seed", a.seed, "|", sum(v.numel() for v in w.values()), "numbers; first key", sorted(w)[0],
      "| checksum", round(sum(v.double().abs().sum().item() for v in w.values()), 4))
