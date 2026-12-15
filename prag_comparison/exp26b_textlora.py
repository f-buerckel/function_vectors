"""Experiment 26b: one LoRA per passage trained only on the passage text (no questions, no chat template).

PRAG's LoRA configuration and starting weights (rank 2, alpha 32, gate/up/down_proj of all layers; exp22_run.py base,
seed 42). Loss: cross-entropy on every passage token after the first. AdamW, lr 3e-4 (PRAG's), one step per epoch on
the whole passage; 150 steps = the step budget of experiment 26's PRAG LoRA (15 examples x 10 epochs). Snapshots after
--snaps steps, saved as <out>/step<s>/<key>/ (the layout exp20_eval.py / exp26b_eval.py read).
Usage: python exp26b_textlora.py --train <train_q10.json> --init <base_weight> --snaps 50 100 150 --out <dir>
       [--keys_from <smoke.json>]"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from exp20_common import check_lora_keys

p = argparse.ArgumentParser()
p.add_argument("--train", required=True); p.add_argument("--init", required=True)
p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--keys_from", help="tests: only the passages of this question file (oracle, ctrl_oracle)")
p.add_argument("--model", default="Qwen/Qwen3-4B"); p.add_argument("--out", required=True)
args = p.parse_args()
print(args, flush=True)

data = json.load(open(args.train))
keys = sorted(data)
if args.keys_from:
    qs = json.load(open(args.keys_from))["questions"]
    keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to("cuda")
for w in model.parameters(): w.requires_grad_(False)
dev = model.device
log, t0 = {}, time.time()
for n, k in enumerate(keys):
    last = f"{args.out}/step{max(args.snaps)}/{k}"
    if os.path.exists(f"{last}/adapter_model.safetensors"):   # a resubmitted job skips trained passages
        continue
    ids = tok(data[k]["passage"], add_special_tokens=False).input_ids
    x = torch.tensor([ids], device=dev); lab = torch.tensor([[-100] + ids[1:]], device=dev)
    with torch.no_grad(): base = model(input_ids=x, labels=lab).loss.item()
    pm = PeftModel.from_pretrained(model, args.init, is_trainable=True)
    tr = [w for w in pm.parameters() if w.requires_grad]
    assert tr and all(w.dtype == torch.float32 for w in tr), {w.dtype for w in tr}
    opt = torch.optim.AdamW(tr, lr=args.lr)
    losses = []
    for s in range(1, max(args.snaps) + 1):
        opt.zero_grad()
        loss = pm(input_ids=x, labels=lab).loss
        loss.backward(); opt.step(); losses.append(loss.item())
        if s in args.snaps:
            d = f"{args.out}/step{s}/{k}"
            pm.save_pretrained(d); check_lora_keys(d)
    model = pm.unload()
    log[k] = {"tokens": len(ids), "loss_unchanged_model": base, "loss_first_step": losses[0],
              **{f"loss_step{s}": losses[s - 1] for s in args.snaps}}
    print(f"{n + 1}/{len(keys)} {k} {len(ids)} tokens: unchanged {base:.3f}, step 1 {losses[0]:.3f}, "
          + ", ".join(f"step {s} {losses[s - 1]:.4f}" for s in args.snaps) + f" ({time.time() - t0:.0f} s)", flush=True)
os.makedirs(args.out, exist_ok=True)
old = json.load(open(f"{args.out}/train.json"))["passages"] if os.path.exists(f"{args.out}/train.json") else {}
json.dump({"args": vars(args), "seconds_this_job": time.time() - t0, "passages": {**old, **log},
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done in {time.time() - t0:.0f} s, GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
