"""Experiment 26, data (runs on a CPU, output committed under dataset_files/knowledge/wiki2026/exp26/).

Inputs: experiment 25's pairs (findings/2026-12-15_qwen3-4b_more_pairs_losses/outputs/data/pairs.json), experiment
25's wiki2026.json (questions and passages with experiment 16's rewrite), the never-asked questions
(dataset_files/knowledge/wiki2026/questions_unasked/), PopQA (popQA.tsv of Mallen et al., MIT licence, given as
argument; only the selected 600 rows are written to the repository).

Writes:
  train_q10.json  {key: {"passage", "qa": pairs 1-10}} for the vector arms (81 evidence passages);
  data specs for exp20_eval.py / exp20_train.py (format of exp22's data: {"passages", "questions"}; every question has
  oracle = the passage whose vectors it gets, ctrl_oracle = a passage of another document, top3 = [oracle],
  ctrl_top3 = [ctrl_oracle], so only the 81 passages are used):
    wiki2026.json  the 299 test questions; passages with pairs 1-10 as `qwen3-4b_qa` (PRAG's LoRA trains on them)
    heldout.json   pairs 11-20 whose answer shares nothing with pairs 1-10 (either way, normalised whole words), does
                   not appear in a question of pairs 1-10, has at most 4 words; one per answer and passage;
                   then the hand review in heldout_review.json (78 of 106 kept)
    unasked.json   the never-asked questions (answer + aliases)
    general.json   600 PopQA questions (not "popqa*": exp20_common.load reads such names from PRAG) (most popular subjects; properties occupation, genre, colour left out because
                   their answers are vague); oracle = the 81 passages in turn
    smoke.json     experiment 22's 4 smoke questions (longest passages; own control passage), passages with pairs 1-10
Control passage: the first passage (sorted) of the next document (sorted, cyclic) that has evidence passages.
Usage: python prag_comparison/exp26_prepare.py <popQA.tsv>"""
import csv, glob, json, os, re, string, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F25 = os.path.join(REPO, "findings/2026-12-15_qwen3-4b_more_pairs_losses/outputs/data")
W = os.path.join(REPO, "dataset_files/knowledge/wiki2026")
OUT = os.path.join(W, "exp26")
M = "qwen3-4b"


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
pairs = json.load(open(f"{F25}/pairs.json"))
d = json.load(open(f"{F25}/wiki2026.json"))
keys = sorted(pairs)
docs = sorted({k.split("_")[0] for k in keys})
ctrl_of = {doc: sorted(k for k in keys if k.startswith(docs[(i + 1) % len(docs)]))[0] for i, doc in enumerate(docs)}
ctrl = lambda k: ctrl_of[k.split("_")[0]]
P = {k: {"passage": d["passages"][k]["passage"], f"{M}_rewrite": d["passages"][k][f"{M}_rewrite"],
         f"{M}_qa": [{"question": x["question"], "answer": x["answer"]} for x in pairs[k][:10]]} for k in keys}
os.makedirs(OUT, exist_ok=True)
json.dump({k: {"passage": P[k]["passage"], "qa": P[k][f"{M}_qa"]} for k in keys}, open(f"{OUT}/train_q10.json", "w"), indent=1, ensure_ascii=False)


def spec(name, questions):
    for q in questions:
        q.setdefault("ctrl_oracle", ctrl(q["oracle"])); q["top3"] = [q["oracle"]]; q["ctrl_top3"] = [q["ctrl_oracle"]]
    assert all(q["oracle"] in P and q["ctrl_oracle"] in P for q in questions)
    json.dump({"passages": P, "questions": questions}, open(f"{OUT}/{name}.json", "w"), indent=1, ensure_ascii=False)
    print(f"{name}: {len(questions)} questions, {len({q['oracle'] for q in questions})} passages", flush=True)


spec("wiki2026", [{k: v for k, v in q.items() if k not in ("top3", "ctrl_top3")} for q in d["questions"]])
SMOKE = ["d031_f07_train0", "d026_f06_train0", "d026_f01_train0", "d002_f04_train0"]   # experiment 22's smoke questions
spec("smoke", [{k: v for k, v in q.items() if k not in ("top3", "ctrl_top3")} for q in d["questions"] if q["qid"] in SMOKE])
held, seen = [], set()
for k in keys:
    for i, x in enumerate(pairs[k][10:], 11):
        a = x["answer"]
        if len(a.split()) > 4 or (k, norm(a)) in seen: continue
        if any(has(a, y["answer"]) or has(y["answer"], a) or has(a, y["question"]) for y in pairs[k][:10]): continue
        seen.add((k, norm(a)))
        held.append({"qid": f"held_{k}_{i}", "question": x["question"], "answer": [a], "group": f"held_{k}_{i}", "oracle": k})
# hand review (heldout_review.json, 2026-12-15): drop unanswerable, wrong, echoed, vague, ambiguous, duplicate items
rev = {r["qid"]: r for r in json.load(open(f"{OUT}/heldout_review.json"))["items"]}
assert set(rev) == {q["qid"] for q in held}, "held-out candidates changed since the review"
held = [dict(q, answer=q["answer"] + rev[q["qid"]]["extra_aliases"]) for q in held if rev[q["qid"]]["verdict"] == "keep"]
spec("heldout", held)
un = [it for f in sorted(glob.glob(f"{W}/questions_unasked/*.json")) for it in json.load(open(f))["items"]]
spec("unasked", [{"qid": f"un_{it['qid']}", "question": it["question"], "answer": [it["answer"]] + it["aliases"],
                  "group": f"un_{it['qid']}", "oracle": it["passage_id"]} for it in un])
csv.field_size_limit(10**8)
rows = [r for r in csv.DictReader(open(sys.argv[1]), delimiter="\t") if r["prop"] not in ("occupation", "genre", "color")]
rows.sort(key=lambda r: (-int(r["s_pop"]), int(r["id"])))
rows = rows[:600]
json.dump([{k: r[k] for k in ("id", "subj", "prop", "obj", "s_pop", "question", "possible_answers")} for r in rows],
          open(f"{OUT}/popqa_top600.json", "w"), indent=1, ensure_ascii=False)
spec("general", [{"qid": f"pop_{r['id']}", "question": r["question"], "answer": json.loads(r["possible_answers"]),
                "group": f"pop_{r['id']}", "oracle": keys[i % len(keys)]} for i, r in enumerate(rows)])
