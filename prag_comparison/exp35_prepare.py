"""Experiment 35, data (CPU, login node): 200 new passages with questions nobody in this project wrote.
  pop    PRAG's 300 PopQA questions with their 3 retrieved passages: the first 140 questions of which one of the passages
         states the answer or an alias (whole words); that passage is the question's passage. 1 question per passage.
  squad  SQuAD 1.1 dev (questions written by crowd workers who saw the paragraph): 60 paragraphs of 60-200 words with >= 5
         distinct questions, at most 2 per article, random.Random(0); 5 of their questions each.
  general_known, protect, teacher_general: experiment 28's (8B) or 27's (4B) files; the general questions are dealt
         out over the new passages, 20 training questions per passage (20 i + j mod 300).
  smoke  4 questions on 4 passages.
Files: pop.json (not "popqa", which exp20_common.load reads as PRAG's own data), squad.json, ...
ctrl_oracle = the next passage of the same set (squad: of another article). No test question may equal a general or a
protection question (checked). Files as exp20_common.load expects; the <model>_qa fields are placeholders that only
satisfy its check (the pairs come from exp35_pairs.py into train_q10.json).
Usage: python exp35_prepare.py --squad dev-v1.1.json --popqa <PRAG data_aug/popqa/qwen2.5-1.5b-instruct/total.json>
       --base <exp28/27 data dir> --name qwen3-8b --out <dir>"""
import argparse, json, os, random, re, string
p = argparse.ArgumentParser()
for x in ("squad", "popqa", "base", "name", "out"): p.add_argument("--" + x, required=True)
p.add_argument("--n_pop", type=int, default=140); p.add_argument("--n_squad", type=int, default=60)
a = p.parse_args()


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


has = lambda x, t: bool(norm(x)) and f" {norm(x)} " in f" {norm(t)} "
P, pop, sq = {}, [], []
q_of = lambda k, i, q, ans: {"qid": f"{k}_{i}", "question": q, "answer": ans, "group": f"{k}_{i}", "oracle": k}
for d in json.load(open(a.popqa)):
    hit = [t for t in d["passages"] if any(has(x, t) for x in d["answer"])]
    if not hit or len(pop) == a.n_pop: continue
    k = f"pop{d['test_id']:03d}_p0"
    if hit[0] in {v["passage"] for v in P.values()}: continue
    P[k] = {"passage": hit[0], "title": None}; pop.append(q_of(k, 0, d["question"], d["answer"]))
rnd = random.Random(0); cand = []
for ai, art in enumerate(json.load(open(a.squad))["data"]):
    for pi, par in enumerate(art["paragraphs"]):
        seen, qs = set(), []
        for x in par["qas"]:
            ans = list(dict.fromkeys(y["text"] for y in x["answers"]))
            if norm(x["question"]) not in seen and any(has(y, par["context"]) for y in ans): seen.add(norm(x["question"])); qs.append((x["question"].strip(), ans))
        if 60 <= len(par["context"].split()) <= 200 and len(qs) >= 5: cand.append((ai, pi, art["title"].replace("_", " "), par["context"], qs))
rnd.shuffle(cand); used = {}
for ai, pi, title, text, qs in cand:
    if sum(used.values()) == a.n_squad: break
    if used.get(ai, 0) == 2: continue
    used[ai] = used.get(ai, 0) + 1; k = f"sq{ai:02d}_p{pi:03d}"
    P[k] = {"passage": text, "title": title}
    for i, (q, ans) in enumerate(rnd.sample(qs, 5)): sq.append(q_of(k, i, q, ans))
assert len(pop) == a.n_pop and len(sq) == 5 * a.n_squad, (len(pop), len(sq))
for S in (pop, sq):   # control passage: next passage (squad: next one of another article)
    ks = list(dict.fromkeys(q["oracle"] for q in S))
    for q in S:
        i = ks.index(q["oracle"])
        q["ctrl_oracle"] = next(ks[(i + s) % len(ks)] for s in range(1, len(ks)) if ks[(i + s) % len(ks)].split("_")[0] != q["oracle"].split("_")[0])
        q["top3"], q["ctrl_top3"] = [q["oracle"]], [q["ctrl_oracle"]]
keys = sorted(P)
for v in P.values(): v[f"{a.name}_qa"] = [{"question": "placeholder", "answer": "placeholder"}]; v[f"{a.name}_rewrite"] = ""
gen = json.load(open(f"{a.base}/general_known.json"))["questions"]
for i, q in enumerate(gen):
    q["oracle"], q["ctrl_oracle"] = keys[i % len(keys)], keys[(i + 1) % len(keys)]; q["top3"], q["ctrl_top3"] = [q["oracle"]], [q["ctrl_oracle"]]
prot = sorted({q for v in json.load(open(f"{a.base}/protect.json")).values() for q in v["general"]})
clash = {norm(q["question"]) for q in pop + sq} & ({norm(q["question"]) for q in gen} | {norm(q) for q in prot})
assert not clash, clash
os.makedirs(a.out, exist_ok=True)
w = lambda n, d: json.dump(d, open(f"{a.out}/{n}.json", "w"), indent=1, ensure_ascii=False)
sub = lambda qs: {"passages": {k: P[k] for k in sorted({q[c] for q in qs for c in ("oracle", "ctrl_oracle")})}, "questions": qs}
w("pop", sub(pop)); w("squad", sub(sq)); w("general_known", sub(gen)); w("smoke", sub(pop[:2] + [sq[0], sq[5]]))
w("passages", {k: P[k] for k in keys}); w("protect", {k: {"general": [prot[(20 * i + j) % len(prot)] for j in range(20)], "extra": []} for i, k in enumerate(keys)})
w("teacher_general", json.load(open(f"{a.base}/teacher_general.json")))
words = sorted(len(v["passage"].split()) for v in P.values())
print(f"{a.name}: {len(P)} passages (words median {words[len(words) // 2]}, max {words[-1]}), popqa {len(pop)}, squad {len(sq)}, general {len(gen)}")
