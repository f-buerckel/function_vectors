"""Creates the shared initial weights of the size-matched LoRA arm so that PRAG's official encode.py / inference.py run
it unchanged: rank 1 on down_proj of the 8 layers that carry our vectors, alpha 16 (alpha / rank = 16 as in PRAG's
rank 2, alpha 32). 8 x (8,960 + 1,536) = 83,968 numbers per passage. Saved as offline/<model>/rank=1_alpha=16/base_weight,
the place where encode.py looks for --lora_rank=1 --lora_alpha=16. Seed 42 as in encode.py."""
import os, sys
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from peft import TaskType, get_peft_model, LoraConfig
from root_dir_path import ROOT_DIR
from utils import get_model

LAYERS = [18, 20, 22, 23, 24, 25, 26, 27]
torch.manual_seed(42)
model, _, _ = get_model("qwen2.5-1.5b-instruct")
path = os.path.join(ROOT_DIR, "offline", "qwen2.5-1.5b-instruct", "rank=1_alpha=16", "base_weight")
assert not os.path.exists(path)
model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, target_modules=["down_proj"], layers_to_transform=LAYERS,
                                         inference_mode=False, r=1, lora_alpha=16, lora_dropout=0))
model.print_trainable_parameters()
model.save_pretrained(path)
from safetensors.torch import load_file
w = load_file(os.path.join(path, "adapter_model.safetensors"))
print(len(w), "tensors,", sum(v.numel() for v in w.values()), "numbers; first key", sorted(w)[0])
