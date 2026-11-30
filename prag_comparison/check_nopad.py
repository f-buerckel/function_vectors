"""Trains the LoRA of one passage (PopQA, question 0, passage 0, paper settings) with the examples padded to their
longest length and padded to 700 tokens, each twice, and compares the trained weights (run-to-run noise against the effect of padding). Needs the base weight from a previous run."""
import argparse, os, sys, tempfile
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch, encode, encode_nopad
from safetensors.torch import load_file
from root_dir_path import ROOT_DIR
from utils import get_model, load_data

args = argparse.Namespace(model_name="qwen2.5-1.5b-instruct", augment_model="qwen2.5-1.5b-instruct", dataset="popqa",
                          with_cot=False, per_device_train_batch_size=1, num_train_epochs=2, learning_rate=3e-4)
data = load_data("popqa", None, args.augment_model)[0][1][0]
model, tokenizer, _ = get_model(args.model_name)
init = os.path.join(ROOT_DIR, "offline", args.model_name, "rank=2_alpha=32", "base_weight")
out = {}
for name, pad in [("longest", None), ("longest_again", None), ("700", "700"), ("700_again", "700")]:
    os.environ.pop("PRAG_PAD_TO", None)
    if pad: os.environ["PRAG_PAD_TO"] = pad
    d = tempfile.mkdtemp()
    model = encode.train(data["question"], [data["augment"][0]], args, model, tokenizer, init, d)
    out[name] = load_file(os.path.join(d, "adapter_model.safetensors"))
base = load_file(os.path.join(init, "adapter_model.safetensors"))


def dist(a, b):
    d = torch.cat([(a[k].float() - b[k].float()).flatten() for k in a])
    return f"max {d.abs().max():.2e}, mean {d.abs().mean():.2e}, norm {d.norm():.3e}"


print("change by training (longest vs initial):", dist(out["longest"], base))
print("same padding twice (longest):           ", dist(out["longest"], out["longest_again"]))
print("same padding twice (700):               ", dist(out["700"], out["700_again"]))
print("longest vs padded to 700:               ", dist(out["longest"], out["700"]))
