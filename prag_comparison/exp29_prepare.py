"""Experiment 29: builds the test tasks (CPU, deterministic). Every task is one question with a set of passages whose
items are combined at answer time.

Groups (dataset_files/knowledge/wiki2026/exp29/sets.json):
  A3, A5  wiki2026 questions asked by pairs 1-10 of their passage (exp 27's 'wiki asked', 249): the answer passage
          plus the 2 / 4 best BM25 passages that are not it (n = 3 / 5)
  Bv, Br  two-passage conjunction questions (74; verbatim = glued training questions, reworded): the 2 answer passages
          plus the 3 best BM25 passages that are neither (n = 5); answer = 2 parts
  C       bridge questions (22, reading set): 2 answer passages + 3 BM25 passages; answer = 1 part
  D       the 365 general PopQA questions the unchanged model gets right (general_known): 5 random passages (seed 0)
BM25 (k1 1.2, b 0.75, lower-cased \\w+ tokens) with the question as query over the 81 passages that have items. The
answer passages are always in the set. Per task: set (BM25 order, answer passages included at their rank), bm25 (score
per set passage), gold, distract (set without gold), pairsim (the set passage whose 10 training questions, joined,
score highest with the question under the same BM25 statistics computed over the 81 joined question texts).
Usage: python prag_comparison/exp29_prepare.py   (from the repo root)"""
import collections, json, math, os, random, re

R = "dataset_files/knowledge/wiki2026"
wiki = json.load(open(f"{R}/exp26/wiki2026.json"))
train = json.load(open(f"{R}/exp26/train_q10.json"))
general = json.load(open("findings/2026-12-18_qwen3-4b_memory_formats/outputs/data/general_known.json"))
jump = json.load(open(f"{R}/exp29/jump_questions.json"))
assert len(train) == 81


def norm(s):   # exp 27's tables.py
    import string
    s = ''.join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
tok = lambda s: re.findall(r"\w+", s.lower())


class BM25:
    def __init__(self, texts):
        self.ids = list(texts); self.docs = [collections.Counter(tok(texts[i])) for i in self.ids]
        self.len = [sum(d.values()) for d in self.docs]; self.avg = sum(self.len) / len(self.len)
        self.df = collections.Counter(t for d in self.docs for t in d); self.N = len(self.docs)

    def scores(self, q):
        out = {}
        for i, d, L in zip(self.ids, self.docs, self.len):
            s = 0.0
            for t in tok(q):
                if t in d:
                    idf = math.log(1 + (self.N - self.df[t] + .5) / (self.df[t] + .5))
                    s += idf * d[t] * 2.2 / (d[t] + 1.2 * (.25 + .75 * L / self.avg))
            out[i] = s
        return out


ids = sorted(train)
bm = BM25({k: train[k]["passage"] for k in ids})
bq = BM25({k: " ".join(x["question"] for x in train[k]["qa"]) for k in ids})


def task(tid, group, qid, question, parts, gold, n):
    s = bm.scores(question)
    rank = sorted(ids, key=lambda k: (-s[k], k))
    dis = [k for k in rank if k not in gold][:n - len(gold)]
    st = [k for k in rank if k in gold or k in dis]
    sq = bq.scores(question)
    return {"tid": tid, "group": group, "qid": qid, "question": question, "parts": parts, "gold": list(gold),
            "set": st, "bm25": [round(s[k], 4) for k in st], "distract": dis,
            "pairsim": max(st, key=lambda k: (sq[k], k)), "gold_rank": [rank.index(g) + 1 for g in gold]}


tasks = []
asked = [q for q in wiki["questions"] if any(has(a, p["answer"]) for p in train[q["oracle"]]["qa"] for a in q["answer"])]
assert len(asked) == 249, len(asked)
for n in (3, 5):
    tasks += [task(f"A{n}_{q['qid']}", f"A{n}", q["qid"], q["question"], [q["answer"]], [q["oracle"]], n) for q in asked]
for q in jump["conjunction"]:
    gold = [f["passage"] for f in q["facts"]]; assert len(set(gold)) == 2 and all(g in train for g in gold)
    tasks.append(task(f"Bv_{q['qid']}", "Bv", q["qid"], q["question"], q["parts"], gold, 5))
    tasks.append(task(f"Br_{q['qid']}", "Br", q["qid"], q["question_reworded"], q["parts"], gold, 5))
for q in jump["bridge"]:
    gold = sorted({f["passage"] for f in q["facts"]}); assert len(gold) == 2
    tasks.append(task(f"C_{q['qid']}", "C", q["qid"], q["question"], q["parts"], gold, 5))
rng = random.Random(0)
assert len(general["questions"]) == 365
for q in general["questions"]:
    st = rng.sample(ids, 5)
    tasks.append({"tid": f"D_{q['qid']}", "group": "D", "qid": q["qid"], "question": q["question"], "parts": [q["answer"]],
                  "gold": [], "set": st, "bm25": [1.0] * 5, "distract": st, "pairsim": st[0], "gold_rank": []})
assert len({t["tid"] for t in tasks}) == len(tasks)
out = f"{R}/exp29/sets.json"
json.dump({"passages": {k: train[k]["passage"] for k in ids}, "tasks": tasks}, open(out, "w"), indent=1, ensure_ascii=False)
cnt = collections.Counter(t["group"] for t in tasks)
same = lambda g: sum(d[:4] == t["qid"][:4] for t in tasks if t["group"] == g for d in t["distract"]) / sum(len(t["distract"]) for t in tasks if t["group"] == g)
print(out, dict(cnt))
for g in ("A3", "A5", "Bv", "Br", "C"):
    ts = [t for t in tasks if t["group"] == g]
    print(f"{g}: distractors from the same article {same(g):.2f}; pairsim picks a gold passage "
          f"{sum(t['pairsim'] in t['gold'] for t in ts)}/{len(ts)}; top BM25 is gold {sum(t['set'][0] in t['gold'] for t in ts)}/{len(ts)}")
