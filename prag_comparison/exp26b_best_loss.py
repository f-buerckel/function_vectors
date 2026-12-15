"""Experiment 26b: experiment 26's best vector loss, by the rule approved in the brief (2026-12-15): the highest
`contains` share on the hand-filtered held-out set (the questions of the repository's exp26/heldout.json, 78) at epoch 20;
a tie goes to the higher wiki2026 share at epoch 20. Experiment 26 may have answered the unfiltered 106 questions;
its rows are filtered here by qid.
Usage: python exp26b_best_loss.py <exp26 eval dir> <filtered heldout.json> <out.json>"""
import json, sys
ev, held, out = sys.argv[1:4]
keep = {q["qid"] for q in json.load(open(held))["questions"]}
res = {}
for loss in ("ce", "ce_text", "kd", "kd_text"):
    h = [r for r in json.load(open(f"{ev}/{loss}_ep20_heldout.json"))["rows"] if r["cond"] == "oracle" and r["qid"] in keep]
    w = [r for r in json.load(open(f"{ev}/{loss}_ep20_wiki2026.json"))["rows"] if r["cond"] == "oracle"]
    assert len(h) == len(keep), (loss, len(h), len(keep))
    res[loss] = {"heldout": sum(r["contains"] for r in h) / len(h), "wiki2026": sum(r["contains"] for r in w) / len(w)}
best = max(res, key=lambda l: (res[l]["heldout"], res[l]["wiki2026"]))
json.dump({"best": best, "scores": res, "heldout_questions": len(keep)}, open(out, "w"), indent=1)
for l, s in res.items(): print(f"{l:8} heldout {s['heldout']:.4f}  wiki2026 {s['wiki2026']:.4f}{'   <- best' if l == best else ''}")
