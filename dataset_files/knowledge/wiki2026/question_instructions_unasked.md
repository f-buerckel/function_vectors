# Instructions for writing never-asked questions (experiment 26; given to the question-writing subagents)

A small language model stores each passage below in learned vectors. It was trained on the passage's
**training pairs**: 20 question-answer pairs about the passage. We now test whether it also learned facts of the
passage that **no training pair asks about**. You write those test questions.

The model has never seen these 2026 events. At test time it reads only your question, not the passage, so every
question must be fully self-contained.

## Input

One JSON file per document: the document title and, for each passage, its text (`text`) and its 20
`training_pairs`.

## What to write

For **each passage**, write **up to 5** questions about facts that are stated in the passage and that **no training
pair asks about**. If the passage has fewer such facts, write fewer; 0 is fine. Never stretch.

A fact counts as **asked** (do not use it) if any training pair asks for the same information, even in other
words, or if its answer is the answer (or part of the answer) of any training pair. Read all 20 pairs of the passage
before choosing.

Each fact must be:
- **Stated explicitly** in the passage, not inferred.
- **Specific to the 2026 event or subject:** names, places, numbers, dates, outcomes, people's roles. Avoid general
  background a well-read person would know without the passage.
- **Unambiguous,** with exactly one correct answer.
- **Different from your other facts for this passage.**
- **Short answer:** 1–5 words, copied as written in the passage. No yes/no answers, no whole clauses.

For each question write:
- `evidence`: the sentence from the passage that states the fact, copied **exactly** (character for character).
- `answer`: the short answer, copied exactly from the evidence sentence.
- `aliases`: other acceptable forms, e.g. `["8", "eight"]` or `["Luke Littler", "Littler"]`. May be empty.
- `question`: one question asking for the fact, **in your own words**, not copying the evidence sentence.

Every question must:
- **Name the subject explicitly** enough that it identifies this document, e.g. "In the 2026 Kwara State attacks, …".
  Never write "the event", "the article", "the passage" or "this tournament".
- **Not contain the answer** or give it away, not even partly.
- Be a natural question a user might ask, ending with "?".
- **Not be answerable by a well-informed person without the passage.** If it is, drop it.

## Output

Write one JSON file per document to the path you are given, exactly in this format (valid JSON, UTF-8):

```json
{
  "doc_id": "d002",
  "title": "…",
  "items": [
    {"qid": "d002_p03_u1", "passage_id": "d002_p03", "evidence": "…", "answer": "…", "aliases": ["…"], "question": "…?"}
  ]
}
```

Number the questions of each passage u1, u2, … .

## Check before writing the file

Run this check (Python) on your output and fix every problem it reports:

```python
import json, re, string
def norm(s):
    s = "".join(c for c in s.lower() if c not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
inp = json.load(open(INPUT)); out = json.load(open(OUTPUT))
P = {p["passage_id"]: p for p in inp["passages"]}
for it in out["items"]:
    p = P[it["passage_id"]]
    assert it["evidence"] in p["text"], ("evidence not copied exactly", it["qid"])
    assert it["answer"] in it["evidence"], ("answer not in evidence", it["qid"])
    for a in [it["answer"]] + it["aliases"]:
        assert norm(a) not in norm(it["question"]).split() and f" {norm(a)} " not in f" {norm(it['question'])} ", ("question contains the answer", it["qid"])
        for tp in p["training_pairs"]:
            assert f" {norm(a)} " not in f" {norm(tp['answer'])} " and f" {norm(tp['answer'])} " not in f" {norm(a)} ", ("answer overlaps a training answer", it["qid"], tp)
print(len(out["items"]), "items ok")
```
