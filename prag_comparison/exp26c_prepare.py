"""Experiment 26c, data for the protection terms (CPU; run by exp26c_submit.sh on the login node, because popQA.tsv is
only on the cluster).

Writes <out>/protect.json {key: {"general": [20 questions], "extra": [up to 20 {"question", "source"}]}} and
<out>/general_train.json (the PopQA rows used).
- general: the first 300 PopQA rows after the 600 test rows, by popularity, ordered as experiment 26's test rows, skipping rows whose question text is a test question or already taken (PopQA repeats texts); properties occupation, genre, colour
  left out; sorted by -s_pop, id); experiment 26's 600 test rows are the first 600 of the same order, so the two sets
  share no row (checked by id and by question text). Passage i (sorted keys) gets rows (20 i + j) mod 300, j < 20.
- extra: questions about the passage whose answers no training pair and no test question has. First the passage's
  pairs 11-20 (experiment 25) whose answer shares nothing with pairs 1-10 and with any test answer of the passage
  (wiki2026, held-out, never-asked; normalised whole words, either direction); then, up to 20, training questions
  (pairs 1-10) of other passages of the same document with the same answer filter, in a fixed random order (seed 0).
  Only the questions are used: the teacher (the LoRA-only model) answers them in exp26c_teacher.py.
Usage: python exp26c_prepare.py --pairs <exp25 pairs.json> --data <dataset_files/.../exp26> --popqa <popQA.tsv> --out <dir>"""
import argparse, csv, json, os, random, re, string
p = argparse.ArgumentParser()
p.add_argument("--pairs", required=True); p.add_argument("--data", required=True); p.add_argument("--popqa", required=True)
p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=20)
args = p.parse_args()


def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


has = lambda a, t: bool(norm(a)) and f" {norm(a)} " in f" {norm(t)} "
overlap = lambda a, b: has(a, b) or has(b, a)
pairs = json.load(open(args.pairs))
train = json.load(open(f"{args.data}/train_q10.json"))
keys = sorted(train)
assert all([x["question"] for x in pairs[k][:10]] == [x["question"] for x in train[k]["qa"]] for k in keys), "pairs 1-10 differ"
test_ans, test_q = {k: [] for k in keys}, set()
for s in ("wiki2026", "heldout", "unasked"):
    for q in json.load(open(f"{args.data}/{s}.json"))["questions"]:
        test_ans[q["oracle"]] += q["answer"]; test_q.add(norm(q["question"]))
bad = lambda k, a: any(overlap(a, y["answer"]) for y in pairs[k][:10]) or any(overlap(a, t) for t in test_ans[k])

csv.field_size_limit(10**8)
rows = [r for r in csv.DictReader(open(args.popqa), delimiter="\t") if r["prop"] not in ("occupation", "genre", "color")]
rows.sort(key=lambda r: (-int(r["s_pop"]), int(r["id"])))
test_rows = json.load(open(f"{args.data}/popqa_top600.json"))
assert [r["id"] for r in rows[:600]] == [r["id"] for r in test_rows], "PopQA order differs from experiment 26's test rows"
taken = {norm(r["question"]) for r in test_rows}   # PopQA repeats question texts across rows ("What is Boston the capital of?")
gen, skipped = [], 0
for r in rows[600:]:
    if len(gen) == 300: break
    if norm(r["question"]) in taken: skipped += 1; continue
    gen.append(r); taken.add(norm(r["question"]))
assert len(gen) == 300, len(gen)
print(f"general: {skipped} rows after the test rows skipped because their question text is a test question or already taken", flush=True)
assert not {r["id"] for r in gen} & {r["id"] for r in test_rows} and not {norm(r["question"]) for r in gen} & {norm(r["question"]) for r in test_rows}

out, stats, rng = {}, {"leftover": 0, "sibling": 0}, random.Random(0)
for i, k in enumerate(keys):
    g = [gen[(args.n * i + j) % len(gen)]["question"] for j in range(args.n)]
    extra, seen = [], set()
    for x in pairs[k][10:]:
        if not bad(k, x["answer"]) and norm(x["question"]) not in test_q | seen:
            extra.append({"question": x["question"], "source": "leftover"}); seen.add(norm(x["question"]))
    sib = [x for j in keys if j != k and j.split("_")[0] == k.split("_")[0] for x in pairs[j][:10]]
    rng.shuffle(sib)
    for x in sib:
        if len(extra) >= args.n: break
        if not bad(k, x["answer"]) and norm(x["question"]) not in test_q | seen:
            extra.append({"question": x["question"], "source": "sibling"}); seen.add(norm(x["question"]))
    extra = extra[:args.n]
    for e in extra: stats[e["source"]] += 1
    out[k] = {"general": g, "extra": extra}
os.makedirs(args.out, exist_ok=True)
json.dump(out, open(f"{args.out}/protect.json", "w"), indent=1, ensure_ascii=False)
json.dump([{c: r[c] for c in ("id", "subj", "prop", "obj", "s_pop", "question", "possible_answers")} for r in gen],
          open(f"{args.out}/general_train.json", "w"), indent=1, ensure_ascii=False)
n = [len(v["extra"]) for v in out.values()]
print(f"{len(out)} passages; general: 300 PopQA rows (s_pop {gen[0]['s_pop']}..{gen[-1]['s_pop']}), {args.n} per passage; "
      f"extra per passage min {min(n)} max {max(n)}; sources {stats}", flush=True)
k = "d002_p00" if "d002_p00" in out else keys[0]
print("examples:", k, "| general:", out[k]["general"][:3], "| extra:", [e["question"] for e in out[k]["extra"][:3]], flush=True)
