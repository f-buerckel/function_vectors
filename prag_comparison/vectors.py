"""
Our vector storage inside PRAG's pipeline (official code, commit 43d7e14). Per passage, instead of a LoRA, one vector
per chosen layer is learned and added to that layer's output at every position. Everything else is PRAG's code and
settings: data (load_data), training examples (encode.get_train_data: the passage's generated question-answer pairs
in PRAG's chat prompt, with the passage, with its rewrite and without), loss (language-model loss on the whole
sequence), optimiser (AdamW, batch size 1, fixed order), inference (utils.predict, greedy) and scoring
(utils.evaluate). Vectors start at zero. At inference the vectors of the question's passages are added up (PRAG
concatenates its LoRAs, which adds their weight changes).

Trains and answers in one process; writes predict.json / result.txt like src/inference.py, under
~/PRAG/output_vectors/<tag>/<dataset>/<method>/<subset>/, and all vectors of a subset to vectors.pt.

Usage: python vectors.py --dataset=popqa --sample=300 --num_train_epochs=2 --learning_rate=0.01 --max_new_tokens=20 \
           --layers 18 20 22 23 24 25 26 27 --methods prag combine [--with_cot] [--data_type=...]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import torch
import encode, encode_nopad, prompt_template
from root_dir_path import ROOT_DIR
from utils import get_model, evaluate, predict, load_data


class Vectors(torch.nn.Module):
    """One vector per layer in `layers`, added to the layer's output (the residual stream) at every position."""

    def __init__(self, model, layers):
        super().__init__()
        self.layers = layers
        w = model.get_input_embeddings().weight
        self.v = torch.nn.Parameter(torch.zeros(len(layers), w.shape[1], device=w.device, dtype=torch.float32))
        self.handles = [model.model.layers[l].register_forward_hook(self.hook(i)) for i, l in enumerate(layers)]

    def hook(self, i):
        def f(module, inputs, output):
            return (output[0] + self.v[i].to(output[0].dtype),) + tuple(output[1:])
        return f

    def remove(self):
        for h in self.handles: h.remove()


def train(augment, args, model, tokenizer):
    """As encode.train, with the vectors in place of the LoRA. Returns the trained vectors (layers x hidden size)."""
    prompt_ids = encode.get_train_data(args.augment_model, [augment], tokenizer, args)
    loader = torch.utils.data.DataLoader(encode.TrainingData(prompt_ids, tokenizer), batch_size=1, shuffle=False,
                                         collate_fn=encode.TrainingDataCollator(tokenizer, model.device))
    vec = Vectors(model, args.layers)
    optimizer = torch.optim.AdamW([vec.v], lr=args.learning_rate)
    losses = []
    for epoch in range(args.num_train_epochs):
        for batch in loader:
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    vec.remove()
    return vec.v.detach().clone(), losses


def main(args):
    data_list = load_data(args.dataset, args.data_type, args.augment_model)
    model, tokenizer, generation_config = get_model(args.model_name, max_new_tokens=args.max_new_tokens)
    for p in model.parameters(): p.requires_grad_(False)
    if args.with_cot: prompt_template.get_fewshot(args.dataset)
    if os.environ.get("PRAG_GRAD_CKPT") == "1":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    out_root = os.path.join(ROOT_DIR, "output_vectors", args.tag, args.dataset)
    for filename, fulldata in data_list:
        filename = filename.split(".")[0]
        print(f"### Solving {filename} ###", flush=True)
        fulldata = fulldata if args.sample == -1 else fulldata[:args.sample]
        ret, stored, first, last, t0 = {m: [] for m in args.methods}, [], [], [], time.time()
        for test_id, data in enumerate(fulldata):
            if os.environ.get("PRAG_GRAD_CKPT") == "1": model.train()
            vs = []
            for aug in data["augment"]:
                v, losses = train(aug, args, model, tokenizer)
                vs.append(v); first.append(losses[0]); last.append(losses[-1])
            stored.append(torch.stack(vs).cpu())
            merged = Vectors(model, args.layers)
            merged.v.data = torch.stack(vs).sum(0)
            for m in args.methods:
                text = predict(model, tokenizer, generation_config, data["question"], with_cot=args.with_cot,
                               passages=None if m == "prag" else data["passages"])
                pred = {"test_id": test_id, "question": data["question"], "answer": data["answer"], "text": text}
                pred.update(evaluate(text, data["answer"], args.with_cot))
                ret[m].append(pred)
            merged.remove()
            if test_id % 20 == 0:
                print(f"{test_id} {time.time()-t0:.0f}s loss first step {sum(first)/len(first):.3f} last step "
                      f"{sum(last)/len(last):.3f} | " + " ".join(f"{m} f1 {sum(float(d['f1']) for d in ret[m])/len(ret[m]):.4f}" for m in args.methods), flush=True)
        for m in args.methods:
            d = os.path.join(out_root, m, filename)
            os.makedirs(d, exist_ok=True)
            json.dump(ret[m], open(os.path.join(d, "predict.json"), "w"), indent=4)
            s = "".join(f"{k}\t{round(sum(float(x[k]) for x in ret[m]) / len(ret[m]), 4)}\n" for k in ["em", "f1", "prec", "recall"])
            s += f"loss_first_step\t{sum(first)/len(first):.4f}\nloss_last_step\t{sum(last)/len(last):.4f}\n"
            open(os.path.join(d, "result.txt"), "w").write(s + "\n" + json.dumps(vars(args), indent=4))
            print(f"== {d}\n{s}", flush=True)
        torch.save({"layers": args.layers, "vectors": stored}, os.path.join(out_root, f"vectors_{filename}.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="qwen2.5-1.5b-instruct")
    p.add_argument("--augment_model", default=None)
    p.add_argument("--dataset", required=True)
    p.add_argument("--data_type")
    p.add_argument("--with_cot", action="store_true")
    p.add_argument("--sample", type=int, default=-1)
    p.add_argument("--num_train_epochs", type=int, required=True)
    p.add_argument("--learning_rate", type=float, required=True)
    p.add_argument("--max_new_tokens", type=int, required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--methods", nargs="+", default=["prag", "combine"])
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    args.augment_model = args.augment_model or args.model_name
    args.tag = args.tag or f"layers={'-'.join(map(str, args.layers))}_lr={args.learning_rate}_epoch={args.num_train_epochs}"
    print(args, flush=True)
    main(args)
