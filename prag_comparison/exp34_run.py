"""Experiment 34: runs exp30_train.py (same examples, loss, protection, order) or exp28_eval.py (same answering and
scoring) with feature-gated items (exp34_common.FMem).
Usage: python exp34_run.py train T|R <gates.pt> <arguments of exp30_train.py without --kind/--k>
       python exp34_run.py eval <arguments of exp28_eval.py>"""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import json, torch
import exp28_common
from exp34_common import CODE, FMem

cmd = sys.argv[1]
if cmd == "train":
    kind, path, rest = sys.argv[2], sys.argv[3], sys.argv[4:]
    G = torch.load(path); row = {k: i for i, k in enumerate(G["keys"])}
    val = lambda n: rest[rest.index(n) + 1] if n in rest else None
    keys = sorted(json.load(open(val("--train"))))
    if val("--keys_from"):   # the passages exp30_train.py trains, in its order
        qs = json.load(open(val("--keys_from")))["questions"]; keys = sorted({q["oracle"] for q in qs} | {q["ctrl_oracle"] for q in qs})
    exp28_common.Mem = lambda model, tok, k_, code: FMem(model, tok, code, G[kind], [row[k] for k in keys])
    sys.argv = ["exp30_train.py", "--kind", "V", "--k", str(CODE[kind])] + rest
    runpy.run_path(f"{HERE}/exp30_train.py", run_name="__main__")
    m = torch.load(f"{val('--out')}/ep{rest[rest.index('--snaps') + 1]}/mem.pt")
    assert m["keys"] == keys and all(torch.equal(m["params"]["w"][i], G[kind]["w"][row[k]]) for i, k in enumerate(keys)), "gates of the wrong passage"
    print("gates belong to their passages: ok", flush=True)
elif cmd == "eval":
    exp28_common.Mem = lambda model, tok, k_, code: FMem(model, tok, code) if code in CODE.values() else exp28_common_Mem(model, tok, k_, code)
    from exp27_common import Mem as exp28_common_Mem
    sys.argv = ["exp28_eval.py"] + sys.argv[2:]
    runpy.run_path(f"{HERE}/exp28_eval.py", run_name="__main__")
else: raise SystemExit(__doc__)
