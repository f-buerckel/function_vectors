"""Experiment 20: trains the stored items of every passage of a dataset once (a passage used by several questions is
trained once), for one arm and one learning rate, and saves them after each epoch in --snaps. Training has no
learning-rate schedule, so the items after k epochs of a longer run are those of a k-epoch run (tested: exp20_test.py).

  --arm lora     PRAG's LoRA and training (rank/alpha as given; starting weights of --seed), one passage at a time;
                 saved as <out>/ep<k>/<key>/ in peft's format, as PRAG's offline/ tree.
  --arm vectors  vectors on --layers, recipe prag or own (exp20_common.py; --contrast n adds the contrast term of
                 experiments 10-15 to the own recipe), several passages per forward pass;
                 saved as <out>/ep<k>/vectors.pt {keys, layers, v: passages x layers x hidden}.
Usage: python exp20_train.py --data popqa:0:100 --arm vectors --recipe own --layers all --lr 0.01 --snaps 10 20 50 --out ~/exp20/items/<name>
"""
import argparse, json, os, time
import torch
from exp20_common import M, load, examples, train_vectors, train_lora, lora_base, check_lora_keys
from utils import get_model

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--arm", required=True, choices=["lora", "vectors"])
p.add_argument("--recipe", default="prag", choices=["prag", "own"])
p.add_argument("--layers", nargs="+", default=["all"])
p.add_argument("--lr", type=float, required=True)
p.add_argument("--snaps", type=int, nargs="+", required=True)
p.add_argument("--rank", type=int, default=2); p.add_argument("--alpha", type=int, default=32)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--contrast", type=int, default=0, help="vectors, own recipe: contrast questions per passage and step")
p.add_argument("--contrast_weight", type=float, default=1.0)
p.add_argument("--max_tokens", type=int, default=1200, help="vectors: padded tokens per forward pass (1500: 13.5 GB peak on the longest passages)")
p.add_argument("--limit", type=int, default=-1, help="only the first n passages (tests)")
p.add_argument("--out", required=True)
args = p.parse_args()
args.out = os.path.expanduser(args.out)
print(args, flush=True)

passages, _ = load(args.data)
keys = list(passages)[:args.limit] if args.limit > 0 else list(passages)
model, tokenizer, _ = get_model(M)
for q in model.parameters(): q.requires_grad_(False)
t0 = time.time()
if args.arm == "vectors":
    if torch.cuda.get_device_properties(0).total_memory < 12 * 2**30: args.max_tokens = min(args.max_tokens, 400)  # 11 GB cards
    assert all(not os.path.exists(f"{args.out}/ep{e}/vectors.pt") for e in args.snaps), "output exists"
    layers = list(range(model.config.num_hidden_layers)) if args.layers == ["all"] else [int(l) for l in args.layers]
    exs = [examples(passages[k], args.recipe, tokenizer) for k in keys]
    print(f"{len(keys)} passages, {len(exs[0])} examples each, longest {max(len(i) for e in exs for i, _ in e)} tokens, "
          f"{len(layers)} layers", flush=True)
    groups = [k.split("_")[0] for k in keys]   # PopQA: the question (q<i>_p<j>); wiki2026: the document (d<nnn>_p<jj>)
    assert not args.contrast or args.recipe == "own"
    snaps, first, last = train_vectors(model, tokenizer, exs, layers, args.lr, args.snaps, args.max_tokens,
                                       log=lambda s: print(s, flush=True), contrast=args.contrast, weight=args.contrast_weight, groups=groups)
    for e, v in snaps.items():
        os.makedirs(f"{args.out}/ep{e}", exist_ok=True)
        torch.save({"keys": keys, "layers": layers, "v": v, "args": vars(args)}, f"{args.out}/ep{e}/vectors.pt")
        print(f"epoch {e}: largest value {v.abs().max():.4f}, mean norm per layer vector {v.norm(dim=-1).mean():.3f}")
else:
    assert args.recipe == "prag"
    init = lora_base(args.rank, args.alpha, args.seed)
    first = last = n = 0
    for i, k in enumerate(keys):
        dirs = {e: f"{args.out}/ep{e}/{k}" for e in args.snaps}
        if all(os.path.exists(f"{d}/adapter_model.safetensors") for d in dirs.values()): continue
        model, f, l = train_lora(model, tokenizer, passages[k], init, args.lr, args.snaps, dirs)
        first += f; last += l; n += 1
        if n == 1: [check_lora_keys(d) for d in dirs.values()]
        if i % 50 == 0: print(f"{i + 1}/{len(keys)} {time.time() - t0:.0f}s loss first step {first / n:.3f} last step {last / n:.3f}", flush=True)
    first, last = first / max(n, 1), last / max(n, 1)
    [check_lora_keys(f"{args.out}/ep{e}/{keys[-1]}") for e in args.snaps]
json.dump({"args": vars(args), "passages": len(keys), "seconds": time.time() - t0, "loss_first_step": first, "loss_last_step": last,
           "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30}, open(f"{args.out}/train.json", "w"), indent=1)
print(f"done: {len(keys)} passages in {time.time() - t0:.0f} s, loss first step {first:.3f} last step {last:.3f}, "
      f"GPU peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
