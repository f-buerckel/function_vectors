"""Experiment 21, data (no model): the 299 wiki2026 questions of experiment 20 with the single-passage condition only,
and the training data Qwen3-4B wrote for the passages in experiment 16 (prag_augmented.json: one rewrite and 3
question-answer pairs per passage, from src/augment_documents_prag.py; PRAG-style prompts, not PRAG's own).

Per question: `oracle` = the passage that holds the fact's evidence sentence, `ctrl_oracle` = that of a question of
another document (both as in exp20_prepare.py). exp20_common.load also wants `top3` / `ctrl_top3`; they are set to
the same single passage, so only the 81 evidence passages are trained. Also writes a 4-question file with the longest
passages (worst case for memory) for the smoke test.
Usage: python exp21_prepare.py <wiki2026 dir> <out.json> <smoke.json>"""
import json, sys
D, out, smoke = sys.argv[1:4]
M = "qwen3-4b"
old = json.load(open(f"{D}/exp20_wiki2026.json"))
aug = {f"{a['doc_id']}_{p['pid']}": p for a in json.load(open(f"{D}/prag_augmented.json")) for p in a["passages"]}
table = {}
for k, p in old["passages"].items():
    a = aug[k]
    assert a["text"] == p["passage"] and a["rewrite"] and len(a["qa"]) == 3 and all(x["question"] and x["answer"] for x in a["qa"]), k
    table[k] = {"passage": a["text"], f"{M}_rewrite": a["rewrite"], f"{M}_qa": [{"question": x["question"], "answer": x["answer"]} for x in a["qa"]]}
rows = [{**{k: q[k] for k in ("qid", "question", "answer", "group", "doc_id", "phrasing", "oracle", "ctrl_oracle", "donor")},
         "top3": [q["oracle"]], "ctrl_top3": [q["ctrl_oracle"]]} for q in old["questions"]]
json.dump({"passages": table, "questions": rows}, open(out, "w"), indent=1, ensure_ascii=False)
used = {r[c] for r in rows for c in ("oracle", "ctrl_oracle")}
size = lambda k: len((table[k]["passage"] + table[k][f"{M}_rewrite"]).split())
longest = sorted(used, key=size)[-4:]
pick = [next(r for r in rows if r["oracle"] == k) for k in longest]
for r in pick: r["ctrl_oracle"] = r["ctrl_top3"][0] = longest[(longest.index(r["oracle"]) + 1) % 4]
json.dump({"passages": table, "questions": pick}, open(smoke, "w"), indent=1, ensure_ascii=False)
print(f"{len(rows)} questions, {len(used)} passages used of {len(table)}; smoke: {longest}, {[size(k) for k in longest]} words (passage + rewrite)")
