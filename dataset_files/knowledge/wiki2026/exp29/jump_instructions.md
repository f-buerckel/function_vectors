# Writing two-passage questions (experiment 29)

You get one wiki2026 article as `jump_input/<doc>.json`: its passages (id → passage text) and, per passage, the 10
question–answer pairs (`pair` 1–10) a per-passage memory was trained on. Write questions that can only be answered
with facts from **two different passages** of this article, where **each of the two facts is the answer of one
training pair** of its passage (the memories only hold what their pairs ask).

## Two types, per article

- **conjunction (6 questions):** asks for two things at once; the gold answer has two parts, fact A (pair of passage
  p) and fact B (pair of passage q). Example: "In the 2026 Afghanistan–Pakistan war, who called the conflict an
  'open war', and in which month did it begin?" → parts ["Khawaja Asif"], ["February 2026", "February"].
  No "which came first / which is larger" questions (the answer is one of two named options, so guessable).
- **bridge (4 questions):** the answer of pair A (passage p) is an entity that pair B (passage q) asks about or
  that appears in pair B's question; write one question that describes the entity by fact A without naming it and
  asks for B's answer. Gold answer = B's answer only. Example shape: "What did <the person who called the war an
  'open war'> announce on …?" Only write a bridge if it is natural; otherwise write a 7th/8th conjunction instead
  and say so.

## Rules

1. p ≠ q. Each part must be stated in its passage (copy the answer span as it appears there; add 1–3 aliases:
   shorter forms, other spellings).
2. Neither passage alone may answer the whole question. For bridges, the question must not name the bridge entity
   or the final answer.
3. Start each question with the article's event as the training pairs do ("In the 2026 …,"), so it is clear
   what it is about, but do not add facts beyond what is needed.
4. Do not reuse the same pair in more than two of your questions; spread over as many passages as you can.
5. Ask only what the pairs' answers support; if a pair's answer looks wrong for its passage, do not use that pair.
6. English, one sentence, at most 40 words.

## Output

Write `jump_raw/<doc>.json`: a list of objects

```json
{"qid": "<doc>_j01", "type": "conjunction" | "bridge", "question": "...",
 "parts": [["answer A", "alias"], ["answer B", "alias"]],     // conjunction: 2 parts; bridge: 1 part (B)
 "facts": [{"passage": "<doc>_pXX", "pair": 3, "fact": "short statement of fact A"},
           {"passage": "<doc>_pYY", "pair": 7, "fact": "short statement of fact B"}],
 "bridge_entity": "..." | null,
 "note": "anything doubtful"}
```

Check the file parses as JSON (comments above are only explanation; do not write them).
