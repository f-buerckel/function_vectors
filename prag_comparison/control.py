"""Two controls for PRAG's benchmarks, scored with PRAG's code (utils.predict / utils.evaluate), no passages in the prompt:
  none:  the unchanged model (what does it already know, and how is its answer format scored?)
  shift: the model with the merged LoRAs of ANOTHER question's passages (question i gets those of question i+1).
         These LoRAs carry PRAG's training (answer format) but not this question's passages; the difference to PRAG
         with the right LoRAs is what the passage-specific storage adds.
Writes predict.json / result.txt to ~/PRAG/output_control/<dataset>/<method>/<subset>/.
Usage: python control.py --dataset=popqa --num_train_epochs=2 --max_new_tokens=20 [--with_cot] [--data_type=...]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
from peft import PeftModel
import prompt_template
from root_dir_path import ROOT_DIR
from utils import get_model, evaluate, predict, load_data

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True); p.add_argument("--data_type")
p.add_argument("--with_cot", action="store_true")
p.add_argument("--num_train_epochs", type=int, required=True)
p.add_argument("--max_new_tokens", type=int, required=True)
p.add_argument("--sample", type=int, default=300)
args = p.parse_args()
M = "qwen2.5-1.5b-instruct"
model, tokenizer, gen = get_model(M, max_new_tokens=args.max_new_tokens)
if args.with_cot: prompt_template.get_fewshot(args.dataset)
adapters = os.path.join(ROOT_DIR, "offline", M, "rank=2_alpha=32", args.dataset,
                        f"lr=0.0003_epoch={args.num_train_epochs}_{'cot' if args.with_cot else 'direct'}", f"aug_model={M}")
for filename, full in load_data(args.dataset, args.data_type, M):
    filename, full = filename.split(".")[0], full[:args.sample]
    ret = {"none": [], "shift": []}
    for i, data in enumerate(full):
        def add(method, mdl):
            text = predict(mdl, tokenizer, gen, data["question"], with_cot=args.with_cot, passages=None)
            ret[method].append({"test_id": i, "question": data["question"], "answer": data["answer"], "text": text,
                                **evaluate(text, data["answer"], args.with_cot)})
        add("none", model)
        j = (i + 1) % len(full)
        n = len(full[j]["passages"])
        for pid in range(n):
            path = os.path.join(adapters, filename, f"data_{j}", f"passage_{pid}")
            if pid == 0: model = PeftModel.from_pretrained(model, path, adapter_name="0", is_trainable=False)
            else: model.load_adapter(path, adapter_name=str(pid))
        model.add_weighted_adapter(adapters=[str(k) for k in range(n)], weights=[1] * n, adapter_name="merge", combination_type="cat")
        model.set_adapter("merge")
        add("shift", model)
        model.delete_adapter("merge")
        model = model.unload()
    for m, r in ret.items():
        d = os.path.join(ROOT_DIR, "output_control", args.dataset, m, filename)
        os.makedirs(d, exist_ok=True)
        json.dump(r, open(os.path.join(d, "predict.json"), "w"), indent=4)
        s = "".join(f"{k}\t{round(sum(float(x[k]) for x in r) / len(r), 4)}\n" for k in ["em", "f1", "prec", "recall"])
        open(os.path.join(d, "result.txt"), "w").write(s)
        print(f"== {args.dataset} {filename} {m}: " + s.replace("\n", " "), flush=True)
