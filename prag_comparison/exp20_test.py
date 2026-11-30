"""Experiment 20: tests of the shortcuts, against the code of experiment 19.
 1 LoRA snapshots: the LoRA saved after epoch 2 of a run equals (a) the one of a run that saves only then, (b) PRAG's
   own LoRA of that passage at the paper's settings (official encode.py, experiment 19); epoch 1 of a 2-epoch run
   equals a 1-epoch run.
 2 Vectors: train_vectors, one passage at a time, against vectors.py's train (experiment 19); epoch-1 snapshot of a
   2-epoch run against a 1-epoch run.
 3 Vectors trained together against one by one, for both recipes; stores are saved for an answer comparison.
 4 Worst case: the longest passages, all layers, PRAG's recipe: memory and time per step.
Usage: python exp20_test.py"""
import json, os, shutil, time, types
import torch
from safetensors.torch import load_file
from exp20_common import M, E, load, examples, train_vectors, train_lora, lora_base
from utils import get_model
import vectors as v19

T = f"{E}/test"; shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
passages, questions = load("popqa:0:200")
keys = list(passages)
model, tok, _ = get_model(M)
for q in model.parameters(): q.requires_grad_(False)
ALL = list(range(model.config.num_hidden_layers)); L8 = [18, 20, 22, 23, 24, 25, 26, 27]
diff = lambda a, b: f"max |diff| {(a - b).abs().max():.2e}, |diff|/|a| {(a - b).norm() / a.norm():.2e}"

print("== 1 LoRA snapshots")
init = lora_base(2, 32)
def lora(snaps, name, k="q0_p0"):
    global model
    t = time.time()
    model, f, l = train_lora(model, tok, passages[k], init, 3e-4, snaps, {e: f"{T}/{name}/ep{e}" for e in snaps})
    print(f"  {name}: {time.time() - t:.1f} s for {max(snaps)} epochs, loss {f:.3f} -> {l:.3f}")
    return {e: load_file(f"{T}/{name}/ep{e}/adapter_model.safetensors") for e in snaps}
a, b, c = lora([1, 2], "l12"), lora([2], "l2"), lora([1], "l1")
ref = load_file(os.path.expanduser(f"~/PRAG/offline/{M}/rank=2_alpha=32/popqa/lr=0.0003_epoch=2_direct/aug_model={M}/total/data_0/passage_0/adapter_model.safetensors"))
cmp = lambda x, y: (set(x) == set(y), max((x[k].float() - y[k].float()).abs().max().item() for k in x), max(x[k].abs().max().item() for k in x))
print("  epoch 2 of [1,2] vs run saving only epoch 2: same keys %s, max |diff| %.2e (largest value %.3f)" % cmp(a[2], b[2]))
print("  epoch 2 of [1,2] vs PRAG's official LoRA:    same keys %s, max |diff| %.2e (largest value %.3f)" % cmp(a[2], ref))
print("  epoch 1 of [1,2] vs 1-epoch run:             same keys %s, max |diff| %.2e (largest value %.3f)" % cmp(a[1], c[1]))
t = time.time(); lora([5], "l5", "q1_p0"); print(f"  5 epochs incl. loading and saving: {time.time() - t:.1f} s per passage")

print("== 2 vectors against vectors.py (8 layers, PRAG's recipe, lr 3e-3)")
ks = keys[:3]
exs = [examples(passages[k], "prag", tok) for k in ks]
mine, _, _ = train_vectors(model, tok, exs, L8, 3e-3, [1, 2], 1, log=lambda s: None)
for ep in (1, 2):
    a19 = types.SimpleNamespace(augment_model=M, layers=L8, learning_rate=3e-3, num_train_epochs=ep, with_cot=False)
    old = torch.stack([v19.train(passages[k], a19, model, tok)[0].float().cpu() for k in ks])
    print(f"  epoch {ep} snapshot vs vectors.py with {ep} epoch(s): {diff(old, mine[ep])}; largest value {old.abs().max():.4f}")

print("== 3 vectors trained together vs one by one")
for recipe, lr, ep, n, name in [("own", 1e-2, 20, 30, "own"), ("prag", 3e-3, 5, 12, "prag")]:
    ks = keys[:n]; exs = [examples(passages[k], recipe, tok) for k in ks]; res = {}
    for mode, mt in [("seq", 1), ("bat", 1500)]:
        torch.cuda.reset_peak_memory_stats(); t = time.time()
        res[mode], f, l = train_vectors(model, tok, exs, ALL, lr, [ep], mt, log=lambda s: None)
        dt = time.time() - t
        print(f"  {recipe} {mode}: {n} passages x {ep} epochs x {len(exs[0])} steps in {dt:.1f} s = {dt / n / ep:.3f} s per passage-epoch, "
              f"loss {f:.3f} -> {l:.3f}, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        os.makedirs(f"{T}/{name}_{mode}/ep{ep}")
        torch.save({"keys": ks, "layers": ALL, "v": res[mode][ep]}, f"{T}/{name}_{mode}/ep{ep}/vectors.pt")
    s, b = res["seq"][ep], res["bat"][ep]
    cos = torch.nn.functional.cosine_similarity(s.flatten(1), b.flatten(1)).min()
    print(f"  {recipe}: {diff(s, b)}, largest value {s.abs().max():.3f}, smallest cosine per passage {cos:.6f}")

print("== 4 worst case: longest passages, all layers, PRAG's recipe, 1500 tokens per pass")
allp = dict(passages)
w = json.load(open(f"{E}/data/wiki2026.json"))["passages"]
allp.update({k: p for k, p in w.items() if p[f"{M}_qa"]})
exs = sorted((examples(p, "prag", tok) for p in allp.values()), key=lambda e: -max(len(i) for i, _ in e))[:8]
print("  longest examples (tokens):", [max(len(i) for i, _ in e) for e in exs], "of", len(allp), "passages")
torch.cuda.reset_peak_memory_stats(); t = time.time()
train_vectors(model, tok, exs, ALL, 3e-3, [1], 1500, log=lambda s: print("  " + s))
print(f"  {time.time() - t:.1f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB of {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}")
for e in exs[:1]:
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    train_vectors(model, tok, [e], ALL, 3e-3, [1], 1, log=lambda s: None)
    print(f"  longest passage alone: {time.time() - t:.1f} s per epoch, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
print("tests done")
