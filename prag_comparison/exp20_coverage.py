"""Experiment 20: for every question with an answer passage (`oracle`), whether one of the 3 question-answer pairs
generated for that passage has the question's answer (the answer or an alias occurs in the pair's answer as whole
words, normalised as PRAG's F1). These are the pairs every arm trains on. Writes {dataset: {qid: 0/1}}.
Usage: python exp20_coverage.py ~/exp20/coverage.json"""
import json, os, sys
from exp20_common import load, M
from utils import BaseDataset
norm = BaseDataset.normalize_answer
out = {}
for spec in ("popqa:0:100", "popqa:100:200", "wiki2026"):
    P, Q = load(spec)
    out[spec.replace(":", "-")] = {q["qid"]: int(any(f" {norm(a)} " in f" {norm(x['answer'])} " for x in P[q["oracle"]][f"{M}_qa"] for a in q["answer"] if norm(a)))
                                   for q in Q if "oracle" in q}
    v = out[spec.replace(":", "-")].values()
    print(spec, len(v), "questions with an answer passage,", sum(v), "asked by a generated pair")
json.dump(out, open(os.path.expanduser(sys.argv[1]), "w"))
