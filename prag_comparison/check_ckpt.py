"""Gradient checkpointing: (1) trains the LoRA of PopQA question 0 passage 0 without and with it and compares the
weights; (2) trains the longest passage of 2WikiMultihopQA and of HotpotQA with it and prints the peak GPU memory."""
import argparse, os, sys, tempfile
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch, encode, encode_nopad, prompt_template
from safetensors.torch import load_file
from root_dir_path import ROOT_DIR
from utils import get_model, load_data

M = "qwen2.5-1.5b-instruct"
model, tokenizer, _ = get_model(M)
init = os.path.join(ROOT_DIR, "offline", M, "rank=2_alpha=32", "base_weight")
ns = lambda ds, cot, ep: argparse.Namespace(model_name=M, augment_model=M, dataset=ds, with_cot=cot,
                                            per_device_train_batch_size=1, num_train_epochs=ep, learning_rate=3e-4)


def dist(a, b):
    d = torch.cat([(a[k].float() - b[k].float()).flatten() for k in a])
    return f"max {d.abs().max():.2e}, mean {d.abs().mean():.2e}, norm {d.norm():.3e}"


data = load_data("popqa", None, M)[0][1][0]
out = {}
for name, flag in [("plain", "0"), ("ckpt", "1"), ("ckpt_again", "1"), ("plain_again", "0")]:
    os.environ["PRAG_GRAD_CKPT"] = flag
    d = tempfile.mkdtemp()
    torch.cuda.reset_peak_memory_stats()
    model = encode.train(data["question"], [data["augment"][0]], ns("popqa", False, 2), model, tokenizer, init, d)
    out[name] = load_file(os.path.join(d, "adapter_model.safetensors"))
    print(name, f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB", sorted(out[name])[0], flush=True)
base = load_file(os.path.join(init, "adapter_model.safetensors"))
print("change by training:        ", dist(out["plain"], base))
print("plain twice:               ", dist(out["plain"], out["plain_again"]))
print("checkpointing twice:       ", dist(out["ckpt"], out["ckpt_again"]))
print("plain vs checkpointing:    ", dist(out["plain"], out["ckpt"]), flush=True)

os.environ["PRAG_GRAD_CKPT"] = "1"
for ds, ep in [("2wikimultihopqa", 1), ("hotpotqa", 2)]:
    args = ns(ds, True, ep)
    prompt_template.get_fewshot(ds)
    worst, lengths = (0, None), []
    for fn, full in load_data(ds, None, M):
        for did, x in enumerate(full[:300]):
            for pid, aug in enumerate(x["augment"]):
                n = max(len(p) for p in encode.get_train_data(M, [aug], tokenizer, args))
                lengths.append(n)
                if n > worst[0]: worst = (n, (fn, did, pid, x, aug))
    lengths.sort()
    n, (fn, did, pid, x, aug) = worst
    print(f"{ds}: {len(lengths)} passages; longest example per passage: median {lengths[len(lengths)//2]}, "
          f"max {n} ({fn} data_{did} passage_{pid})", flush=True)
    torch.cuda.reset_peak_memory_stats()
    d = tempfile.mkdtemp()
    model = encode.train(x["question"], [aug], args, model, tokenizer, init, d)
    w = load_file(os.path.join(d, "adapter_model.safetensors"))
    print(f"  trained; peak GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB; change by training {dist(w, base)}", flush=True)
