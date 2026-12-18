"""Experiment 29, diagnostic: why do 3 PRAG LoRAs merged by PEFT (exp20_eval.py's pattern) answer differently from the
sum of their deltas (exp29_common hooks)? exp29_check.py found logit differences of 0.3 on the first task and 8-18
on the next three. For the first 4 A3 tasks, in the given order, with exp20_eval.py's exact sequence
(from_pretrained '0', load_adapter '1', '2', add_weighted_adapter 'cat' weights 1, set_adapter, ..., delete_adapter,
unload), this prints for two modules:
  - the merge adapter's r, lora_alpha, scaling
  - relative error of PEFT's merged delta (scaling_m B_m A_m) against sum_i scaling_i B_i A_i from the files
  - whether adapters '0', '1', '2' inside PEFT hold the weights of this task's files (stale adapters?)
  - leftover PEFT attributes on the base model after unload
Usage: python exp29_peft_probe.py --sets sets.json --store $WORK/exp26/qwen3-4b/items/lora/ep10 [--reverse]"""
import argparse, json, os
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from peft import PeftModel
import peft

p = argparse.ArgumentParser()
p.add_argument("--sets", required=True); p.add_argument("--store", required=True); p.add_argument("--reverse", action="store_true")
args = p.parse_args()
print("peft", peft.__version__, args, flush=True)
tasks = [t for t in json.load(open(args.sets))["tasks"] if t["group"] == "A3"][:4]
if args.reverse: tasks = tasks[::-1]
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
MODS = ["model.layers.10.mlp.gate_proj", "model.layers.20.mlp.down_proj"]   # PRAG LoRAs: gate, up, down only
cfg = json.load(open(os.path.join(args.store, tasks[0]["set"][0], "adapter_config.json")))
s_file = cfg["lora_alpha"] / cfg["r"]
print("adapter config:", {k: cfg.get(k) for k in ("r", "lora_alpha", "target_modules", "use_rslora", "use_dora")}, flush=True)


def file_delta(k, mod):
    sd = load_file(os.path.join(args.store, k, "adapter_model.safetensors"))
    A = sd[f"base_model.model.{mod}.lora_A.weight"].float().cuda(); B = sd[f"base_model.model.{mod}.lora_B.weight"].float().cuda()
    return A, B


for t in tasks:
    print(f"== {t['tid']} set {t['set']}", flush=True)
    for j, k in enumerate(t["set"]):
        if j == 0: model = PeftModel.from_pretrained(model, os.path.join(args.store, k), adapter_name="0", is_trainable=False)
        else: model.load_adapter(os.path.join(args.store, k), adapter_name=str(j))
    model.add_weighted_adapter(adapters=[str(j) for j in range(len(t["set"]))], weights=[1] * len(t["set"]), adapter_name="merge", combination_type="cat")
    model.set_adapter("merge")
    mc = model.peft_config["merge"]
    print(f"   merge config r={mc.r} lora_alpha={mc.lora_alpha}; active {model.active_adapters}", flush=True)
    for mod in MODS:
        lin = model.base_model.model.get_submodule(mod)
        Am, Bm = lin.lora_A["merge"].weight.float(), lin.lora_B["merge"].weight.float()
        dm = lin.scaling["merge"] * Bm @ Am
        ref = sum(s_file * file_delta(k, mod)[1] @ file_delta(k, mod)[0] for k in t["set"])
        stale = []
        for j, k in enumerate(t["set"]):
            A, B = file_delta(k, mod)
            stale.append(bool(torch.allclose(lin.lora_A[str(j)].weight.float(), A) and torch.allclose(lin.lora_B[str(j)].weight.float(), B)))
        print(f"   {mod}: scaling merge {lin.scaling['merge']:.3f}, adapters {[round(lin.scaling[str(j)], 3) for j in range(len(t['set']))]}; "
              f"|peft - sum| / |sum| = {((dm - ref).norm() / ref.norm()).item():.4f}; |peft| / |sum| = {(dm.norm() / ref.norm()).item():.3f}; "
              f"adapters 0..2 equal this task's files: {stale}", flush=True)
    model.delete_adapter("merge")
    model = model.unload()
    left = [a for a in ("peft_config", "_hf_peft_config_loaded") if hasattr(model, a)]
    print(f"   after unload: {type(model).__name__}, leftover attributes {left}, "
          f"lora modules left {sum('lora' in n for n, _ in model.named_modules())}", flush=True)
