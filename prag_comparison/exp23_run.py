"""Experiment 23: experiment 22's answering without the trailing blank of PRAG's prompt. Nothing is trained.

PRAG's get_prompt without an answer ends with "The answer is " (a blank as the last token); in training the answer
follows "is" directly. This wrapper removes that last token when it is a blank, then runs exp22_run.py unchanged
(same commands and arguments: `eval`, `ceiling`). The log shows the end of the prompt before and after, and the run
fails if no prompt ended with a blank (then the premise is wrong and nothing should be concluded).

Usage: EXP22_MODEL=qwen3-32b $PY exp23_run.py eval --data wiki2026 --arm ... --out ...
       EXP22_MODEL=qwen3-32b $PY exp23_run.py ceiling --data wiki2026 --out ..."""
import os, sys, runpy, atexit
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import utils, prompt_template

assert sys.argv[1] in ("eval", "ceiling"), "experiment 23 only answers; training uses exp22_run.py"
_get_prompt = prompt_template.get_prompt
count = {"prompts": 0, "blank removed": 0}


def get_prompt(tokenizer, question, passages=None, answer=None, with_cot=False):
    ids = _get_prompt(tokenizer, question, passages, answer, with_cot)
    if answer is not None: return ids
    assert isinstance(ids, list), type(ids)
    count["prompts"] += 1
    if tokenizer.decode(ids[-1:]).strip() == "" and tokenizer.decode(ids[-2:-1]).strip() == "is":
        if not count["blank removed"]:
            print(f"prompt end as PRAG builds it: {[tokenizer.decode([t]) for t in ids[-5:]]}\n"
                  f"prompt end used here:         {[tokenizer.decode([t]) for t in ids[-5:-1]]}", flush=True)
        count["blank removed"] += 1
        return ids[:-1]
    return ids


patched = [m for m in (prompt_template, utils) if getattr(m, "get_prompt", None) is _get_prompt]
for m in patched: m.get_prompt = get_prompt
assert utils in patched, "utils.predict does not use prompt_template.get_prompt as expected"


def report():
    print(f"experiment 23: {count}", flush=True)
    if count["prompts"] == 0 or count["blank removed"] != count["prompts"]:
        print("ERROR: not every answering prompt ended with a blank; do not use this output", flush=True)
        os._exit(3)


atexit.register(report)
runpy.run_path(os.path.join(HERE, "exp22_run.py"), run_name="__main__")
