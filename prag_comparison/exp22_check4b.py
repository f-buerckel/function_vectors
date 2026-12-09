"""Experiment 22: does the 4B run reproduce experiment 21? Compares the share of 299 answers that contain the answer
(`oracle`) with experiment 21 (RTX A4000): vectors lr 1e-2 after 10 epochs 0.308, PRAG LoRA after 5 epochs 0.395,
unchanged model 0.023. Allowed difference: 0.03 (9 questions; other GPU, so bfloat16 results can differ a little).
Exit code 1 if any is off: the 8B and 32B jobs depend on this job and then do not start.
Usage: python exp22_check4b.py <$WORK/exp22/qwen3-4b/eval>"""
import json, sys
E = sys.argv[1]
want = {"V_lr0.01_ep10.json": 0.308, "L_lr0.0003_ep5.json": 0.395, "none.json": 0.023}
ok = True
for f, w in want.items():
    s = json.load(open(f"{E}/{f}"))["summary"]
    got = s["oracle"]["contains"] if "oracle" in s else s["none"]["contains"]
    good = abs(got - w) <= 0.03
    ok &= good
    print(f"{f:24} experiment 21 {w:.3f}  now {got:.3f}  {'ok' if good else 'DIFFERENT'}")
sys.exit(0 if ok else 1)
