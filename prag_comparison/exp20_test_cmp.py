"""Compares answers of two evaluation files (same questions): texts, and log-probabilities; or, with 'exp19', the
texts of an evaluation of PRAG's own LoRAs with experiment 19's predict.json (questions from --offset)."""
import json, sys
a = json.load(open(sys.argv[1]))["rows"]
if sys.argv[2] == "exp19":
    b = json.load(open(sys.argv[3])); off = int(sys.argv[4])
    a = [r for r in a if r["cond"] == "top3"]
    same = sum(r["text"] == b[off + i]["text"] and abs(r["f1"] - float(b[off + i]["f1"])) < 1e-9 for i, r in enumerate(a))
    assert all(r["qid"] == f"q{b[off + i]['test_id']}" for i, r in enumerate(a))
    print(f"same text and F1 as experiment 19: {same}/{len(a)}")
else:
    b = json.load(open(sys.argv[2]))["rows"]
    assert [(r["qid"], r["cond"]) for r in a] == [(r["qid"], r["cond"]) for r in b]
    print(f"same text: {sum(x['text'] == y['text'] for x, y in zip(a, b))}/{len(a)}; largest |logp difference| "
          f"{max(abs(x['logp'] - y['logp']) for x, y in zip(a, b)):.4f} (mean logp {sum(x['logp'] for x in a) / len(a):.3f})")
