"""Worst-case memory of LoRA training on the chain-of-thought datasets: for each dataset, finds the passage whose
longest training example has the most tokens (first 300 questions of every subset, as in the reproduction), trains its
LoRA with the paper settings and prints the peak GPU memory."""
import argparse, os, sys, tempfile
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch, encode, encode_nopad, prompt_template
from root_dir_path import ROOT_DIR
from utils import get_model, load_data

M = "qwen2.5-1.5b-instruct"
model, tokenizer, _ = get_model(M)
init = os.path.join(ROOT_DIR, "offline", M, "rank=2_alpha=32", "base_weight")
for ds, cot, ep in [("2wikimultihopqa", True, 1), ("hotpotqa", True, 2), ("complexwebquestions", False, 1)]:
    args = argparse.Namespace(model_name=M, augment_model=M, dataset=ds, with_cot=cot,
                              per_device_train_batch_size=1, num_train_epochs=ep, learning_rate=3e-4)
    if cot: prompt_template.get_fewshot(ds)
    worst, lengths = (0, None), []
    for fn, full in load_data(ds, None, M):
        for did, data in enumerate(full[:300]):
            for pid, aug in enumerate(data["augment"]):
                n = max(len(p) for p in encode.get_train_data(M, [aug], tokenizer, args))
                lengths.append(n)
                if n > worst[0]: worst = (n, (fn, did, pid, data, aug))
    lengths.sort()
    n, (fn, did, pid, data, aug) = worst
    print(f"{ds}: {len(lengths)} passages; longest example per passage: median {lengths[len(lengths)//2]}, "
          f"99% {lengths[int(len(lengths)*.99)]}, max {n} ({fn} data_{did} passage_{pid})", flush=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        model = encode.train(data["question"], [aug], args, model, tokenizer, init, tempfile.mkdtemp())
        print(f"  trained; peak GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print("  OUT OF MEMORY:", str(e)[:200], flush=True); break
