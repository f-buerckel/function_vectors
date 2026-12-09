"""Experiment 22: model size ladder on Qwen3 (4B, 8B, 32B; 14B if 32B fails its smoke test). Experiment 21's setup
(experiment 20's exp20_train.py / exp20_eval.py / exp20_common.py, single-passage condition) on another Qwen3 size.

The model comes from the environment: EXP22_MODEL = qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b; data and results
under $EXP22_ROOT/<model> (default $WORK/exp22). Unchanged from exp21_run.py: base weights bfloat16, trained LoRA
weights and vectors float32, thinking off, device_map="auto".

Changes to experiment 20's code, made here and not in exp20_common.py (its md5 stays that of experiments 20-21):
- Vectors.hook moves the vector to the device of the layer's output (a model split over several GPUs, 32B);
- train_vectors puts the labels on the device of the last hidden state (same reason). Both change nothing on one GPU;
  the 4B run checks that against experiment 21 (exp22_check4b.py).
New command `ceiling`: the unchanged model with the passage that holds the answer in the prompt (PRAG's prompt).

Usage (PY = $WORK/venvs/q3/bin/python):
  EXP22_MODEL=qwen3-8b $PY exp22_run.py base                       LoRA starting weights (rank 2, alpha 32, seed 42)
  EXP22_MODEL=... $PY exp22_run.py train <exp20_train.py arguments>
  EXP22_MODEL=... $PY exp22_run.py eval  <exp20_eval.py arguments>
  EXP22_MODEL=... $PY exp22_run.py ceiling --data wiki2026 --out <file.json>
"""
import os, sys, runpy, time, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import exp20_common as c, utils

MODELS = {"qwen3-4b": "Qwen/Qwen3-4B", "qwen3-8b": "Qwen/Qwen3-8B", "qwen3-14b": "Qwen/Qwen3-14B", "qwen3-32b": "Qwen/Qwen3-32B"}
c.M = os.environ["EXP22_MODEL"]
HF = MODELS[c.M]
c.E = os.path.join(os.environ.get("EXP22_ROOT") or os.path.join(os.environ["WORK"], "exp22"), c.M)


def get_model(model_name, max_new_tokens=20):
    assert model_name == c.M, model_name
    model = AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(HF)
    template = tokenizer.apply_chat_template

    def no_thinking(messages, **kw):
        kw.setdefault("enable_thinking", False)
        return template(messages, **kw)

    tokenizer.apply_chat_template = no_thinking
    probe = tokenizer.decode(tokenizer.apply_chat_template([{"role": "user", "content": "x"}], add_generation_prompt=True))
    assert probe.rstrip().endswith("</think>"), probe   # thinking is off: the empty block is part of the prompt
    gen = dict(num_beams=1, do_sample=False, max_new_tokens=max_new_tokens, return_dict_in_generate=True,
               pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    devs = sorted({str(p.device) for p in model.parameters()})
    print(f"model {HF}, {model.config.num_hidden_layers} layers, hidden {model.config.hidden_size}, "
          f"{next(model.parameters()).dtype}, on {devs}; prompt ends with {probe[-40:]!r}", flush=True)
    return model, tokenizer, gen


utils.get_model = get_model


class Vectors(c.Vectors):
    """exp20_common.Vectors; the vector is moved to the device of the layer's output (model on several GPUs)."""

    def hook(self, i):
        def f(module, inputs, output):
            v = self.v[:, i] if self.rows is None else self.v[self.rows, i]
            return (output[0] + v.unsqueeze(1).to(output[0].device, output[0].dtype),) + tuple(output[1:])
        return f


c.Vectors = Vectors


def train_vectors(model, tokenizer, exs, layers, lr, snaps, max_tokens, log=print, contrast=0, weight=1.0, groups=None, seed=42):
    """exp20_common.train_vectors without the contrast term (not used in experiment 22), with the labels on the device
    of the last hidden state. Otherwise line for line the same (one example per step, AdamW from zero, passages
    trained together up to `max_tokens` padded tokens per forward pass)."""
    assert not contrast, "experiment 22 has no contrast term"
    dev = model.device
    order = sorted(range(len(exs)), key=lambda p: (len(exs[p]), max(len(i) for i, _ in exs[p])))
    chunks, cur = [], []
    for p in order:
        longest = max(len(i) for i, _ in exs[p])
        if cur and (len(exs[p]) != len(exs[cur[0]]) or (len(cur) + 1) * longest > max_tokens): chunks.append(cur); cur = []
        cur.append(p)
    chunks.append(cur)
    hidden = model.get_input_embeddings().weight.shape[1]
    out = {e: torch.zeros(len(exs), len(layers), hidden) for e in snaps}
    first, last, t0 = [], [], time.time()
    for ci, chunk in enumerate(chunks):
        n = len(chunk)
        vec = Vectors(model, layers, n=n)
        opt = torch.optim.AdamW([vec.v], lr=lr)
        for epoch in range(1, max(snaps) + 1):
            for k in range(len(exs[chunk[0]])):
                seqs = [exs[p][k] for p in chunk]
                T = max(len(i) for i, _ in seqs)
                ids = torch.tensor([i + [0] * (T - len(i)) for i, _ in seqs], device=dev)
                mask = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i, _ in seqs], device=dev)
                vec.rows = torch.tensor(list(range(n)), device=dev)
                hid = model.model(input_ids=ids, attention_mask=mask)[0]
                lab = torch.tensor([l + [-100] * (T - len(l)) for _, l in seqs], device=hid.device)
                hd = hid.detach().requires_grad_(True)   # the output layer one sequence at a time (its logits are large)
                grad, losses = torch.zeros_like(hd), []
                for b in range(n):
                    pos = (lab[b, 1:] != -100).nonzero().squeeze(1)
                    loss = torch.nn.functional.cross_entropy(model.lm_head(hd[b, pos]).float(), lab[b, pos + 1])
                    losses.append(loss.item())
                    grad += torch.autograd.grad(loss, hd)[0]
                opt.zero_grad()
                hid.backward(grad)
                opt.step()
                if epoch == 1 and k == 0: first += losses
            if epoch in snaps: out[epoch][chunk] = vec.v.detach().float().cpu()
        last += losses
        vec.remove()
        if ci % 10 == 0 or ci == len(chunks) - 1:
            log(f"chunk {ci + 1}/{len(chunks)} ({n} passages, {T} tokens) {time.time() - t0:.0f}s "
                f"loss first step {sum(first) / len(first):.3f} last step {sum(last) / len(last):.3f}")
    return out, sum(first) / len(first), sum(last) / len(last)


c.train_vectors = train_vectors

_train_lora = c.train_lora


def train_lora(model, tokenizer, aug, init, lr, snaps, save_dirs):
    """As exp20_common.train_lora; first checks once that the trained LoRA weights are float32."""
    if not getattr(train_lora, "checked", False):
        from peft import PeftModel
        m = PeftModel.from_pretrained(model, init, is_trainable=True)
        dt = {p.dtype for p in m.parameters() if p.requires_grad}
        assert dt == {torch.float32}, dt
        print("trained LoRA weights:", dt, sum(p.numel() for p in m.parameters() if p.requires_grad), "numbers", flush=True)
        model = m.unload(); train_lora.checked = True
    return _train_lora(model, tokenizer, aug, init, lr, snaps, save_dirs)


c.train_lora = train_lora


def ceiling(argv):
    """The unchanged model with the question's answer passage (`oracle`) in PRAG's prompt; scores as exp20_eval.py
    (no log-probability)."""
    import argparse
    from utils import evaluate, predict, BaseDataset
    p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=-1)
    a = p.parse_args(argv)
    passages, questions = c.load(a.data)
    if a.limit > 0: questions = questions[:a.limit]
    model, tokenizer, gen = get_model(c.M, max_new_tokens=20)
    norm = BaseDataset.normalize_answer
    rows, t0 = [], time.time()
    for n, q in enumerate(questions):
        text = predict(model, tokenizer, gen, q["question"], with_cot=False, passages=[passages[q["oracle"]]["passage"]])
        t = f" {norm(text)} "
        rows.append({"qid": q["qid"], "group": q["group"], "cond": "ceiling", "text": text,
                     **{k: float(v) for k, v in evaluate(text, q["answer"]).items() if k != "eval_predict"},
                     "contains": int(any(f" {norm(x)} " in t for x in q["answer"] if norm(x)))})
        if n % 25 == 0: print(n, f"{time.time() - t0:.0f}s", flush=True)
    summary = {"ceiling": {"n": len(rows), **{k: round(sum(r[k] for r in rows) / len(rows), 4) for k in ("f1", "em", "contains")}}}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"args": vars(a), "seconds": time.time() - t0, "summary": summary, "rows": rows}, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"== {a.out} ({len(rows)} questions, {time.time() - t0:.0f} s) {summary}", flush=True)


cmd, sys.argv = sys.argv[1], [sys.argv[0]] + sys.argv[2:]
if cmd == "base":
    from peft import TaskType, get_peft_model, LoraConfig
    from safetensors.torch import load_file
    path = os.path.join(os.path.expanduser("~/PRAG"), "offline", c.M, "rank=2_alpha=32", "base_weight")
    if os.path.exists(os.path.join(path, "adapter_model.safetensors")):
        print("exists:", path); sys.exit(0)
    model, _, _ = get_model(c.M)
    torch.manual_seed(42)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, inference_mode=False, lora_dropout=0, r=2,
                                             lora_alpha=32, target_modules=["down_proj", "gate_proj", "up_proj"]))
    model.save_pretrained(path)
    c.check_lora_keys(path)
    w = load_file(os.path.join(path, "adapter_model.safetensors"))
    print(path, "|", sum(v.numel() for v in w.values()), "numbers,", {str(v.dtype) for v in w.values()},
          "| checksum", round(sum(v.double().abs().sum().item() for v in w.values()), 4))
elif cmd in ("train", "eval"):
    runpy.run_path(os.path.join(HERE, f"exp20_{cmd}.py"), run_name="__main__")
    if torch.cuda.is_available():
        print("GPU peak per device (GB):", [round(torch.cuda.max_memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True)
elif cmd == "ceiling":
    ceiling(sys.argv[1:])
else:
    raise SystemExit(__doc__)
