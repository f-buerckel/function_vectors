"""Experiment 22, data (no model): as exp21_prepare.py, for any model and its own training data.
The 299 wiki2026 questions of experiment 20 (single-passage condition: `oracle` = the passage with the fact's evidence,
`ctrl_oracle` = that of a question of another document), and per passage the rewrite and 3 question-answer pairs the
model wrote (exp22_augment.py; for qwen3-4b experiment 16's prag_augmented.json). Writes <out dir>/data/wiki2026.json
and <out dir>/data/smoke.json (4 questions whose passages are the longest: the worst case for memory).

Usage: python exp22_prepare.py <wiki2026 dir> <model short name> <augmented.json> <out dir>"""
import json, os, sys
D, M, augf, out = sys.argv[1:5]
old = json.load(open(f"{D}/exp20_wiki2026.json"))
aug = {f"{a['doc_id']}_{p['pid']}": p for a in json.load(open(augf)) for p in a["passages"]}
rows = [{**{k: q[k] for k in ("qid", "question", "answer", "group", "doc_id", "phrasing", "oracle", "ctrl_oracle", "donor")},
         "top3": [q["oracle"]], "ctrl_top3": [q["ctrl_oracle"]]} for q in old["questions"]]
used = {r[c] for r in rows for c in ("oracle", "ctrl_oracle")}
table, bad = {}, []
for k, p in old["passages"].items():
    a = aug[k]
    assert a["text"] == p["passage"], f"passage split differs: {k}"
    if k in used and not (a.get("rewrite") and len(a.get("qa") or []) == 3 and all(x["question"] and x["answer"] for x in a["qa"])):
        bad.append(k)
    table[k] = {"passage": a["text"], f"{M}_rewrite": a.get("rewrite", ""),
                f"{M}_qa": [{"question": x["question"], "answer": x["answer"]} for x in a.get("qa") or []]}
assert not bad, f"passages used by the questions without a rewrite or 3 pairs: {bad}"
os.makedirs(f"{out}/data", exist_ok=True)
json.dump({"passages": table, "questions": rows}, open(f"{out}/data/wiki2026.json", "w"), indent=1, ensure_ascii=False)
size = lambda k: len((table[k]["passage"] + table[k][f"{M}_rewrite"]).split())
longest = sorted(used, key=size)[-4:]
pick = [dict(next(r for r in rows if r["oracle"] == k)) for k in longest]
for r in pick: r["ctrl_oracle"] = longest[(longest.index(r["oracle"]) + 1) % 4]; r["ctrl_top3"] = [r["ctrl_oracle"]]
json.dump({"passages": table, "questions": pick}, open(f"{out}/data/smoke.json", "w"), indent=1, ensure_ascii=False)
print(f"{M}: {len(rows)} questions, {len(used)} passages used of {len(table)}; smoke: {longest}, "
      f"{[size(k) for k in longest]} words (passage + rewrite)")
for k in sorted(used)[:3]:
    print(" ", k, table[k][f"{M}_qa"])
