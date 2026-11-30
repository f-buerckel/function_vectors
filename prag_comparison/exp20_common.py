"""Experiment 20, shared code: data, training examples, training of the stored items (LoRAs as in PRAG's encode.train,
vectors as in vectors.py), both with snapshots after chosen epochs; vectors of several passages are trained in one
forward pass.

Data: `load(spec)` returns (passages, questions).
  passages   {key: PRAG augmentation of one passage (passage, <model>_rewrite, <model>_qa)}
  questions  [{qid, question, answer (list), group, top3: [keys], ctrl_top3: [keys], (oracle: key, ctrl_oracle: key)}]
  spec 'popqa:<lo>:<hi>'  PRAG's PopQA questions lo..hi-1 with their 3 retrieved passages; control = the passages of the
                          next question of the range (cyclic), as control.py. PopQA marks no evidence passage: `oracle`
                          is the first retrieved passage that states the answer (72 of 100 questions have one; the
                          others get no oracle condition), `ctrl_oracle` that of the next question that has one.
  spec 'wiki2026'         ~/exp20/data/wiki2026.json (exp20_prepare.py, exp20_augment.py).

Recipes (training examples of a passage, from its 3 generated question-answer pairs):
  prag  PRAG's (encode.get_train_data): 2 pairs with the passage and with its rewrite, 1 without; loss on all tokens.
  own   all 3 pairs without the passage; loss on the answer tokens only (everything after "The answer is").
        Optionally with the contrast term of experiments 10-15 (train_vectors).
"""
import json, os, sys, time, types
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

M = "qwen2.5-1.5b-instruct"
E = os.path.expanduser("~/exp20")
ARGS = types.SimpleNamespace(with_cot=False)


def load(spec):
    if spec.startswith("popqa"):
        from utils import load_data, BaseDataset
        _, lo, hi = spec.split(":"); lo, hi = int(lo), int(hi)
        full = load_data("popqa", None, M)[0][1]
        keys = lambda i: [f"q{i}_p{p}" for p in range(len(full[i]["augment"]))]
        passages = {k: a for i in range(lo, hi) for k, a in zip(keys(i), full[i]["augment"])}
        norm = BaseDataset.normalize_answer
        def answer_passage(i):  # the first retrieved passage that states the answer or an alias (whole words), if any
            hit = [k for k in keys(i) if any(f" {norm(a)} " in f" {norm(passages[k]['passage'])} " for a in full[i]["answer"] if norm(a))]
            return hit[0] if hit else None
        questions = [{"qid": f"q{i}", "question": full[i]["question"], "answer": full[i]["answer"], "group": f"q{i}",
                      "top3": keys(i), "ctrl_top3": keys(lo + (i - lo + 1) % (hi - lo))} for i in range(lo, hi)]
        have = [i for i in range(lo, hi) if answer_passage(i)]
        for n, i in enumerate(have):
            questions[i - lo].update(oracle=answer_passage(i), ctrl_oracle=answer_passage(have[(n + 1) % len(have)]))
        return passages, questions
    d = json.load(open(os.path.join(E, "data", f"{spec}.json")))
    used = {k for q in d["questions"] for c in ("top3", "ctrl_top3") for k in q[c]} | {q[c] for q in d["questions"] for c in ("oracle", "ctrl_oracle")}
    passages = {k: d["passages"][k] for k in sorted(used)}
    assert all(p[f"{M}_qa"] for p in passages.values()), "passages without augmentation: run exp20_augment.py"
    return passages, d["questions"]


def examples(aug, recipe, tokenizer):
    """Training examples of one passage: [(input ids, labels)], labels -100 where no loss is taken."""
    import encode
    from prompt_template import get_prompt
    if recipe == "prag":
        return [(ids, list(ids)) for ids in encode.get_train_data(M, [aug], tokenizer, ARGS)]
    out = []
    for qa in aug[f"{M}_qa"]:
        ids = get_prompt(tokenizer, qa["question"], None, qa["answer"])
        pre = get_prompt(tokenizer, qa["question"], None, None)  # ends with "The answer is" (+ a blank)
        n = next((i for i, (a, b) in enumerate(zip(ids, pre)) if a != b), min(len(ids), len(pre)))
        assert len(pre) - 1 <= n < len(ids), (n, len(pre), len(ids))
        out.append((ids, [-100] * n + ids[n:]))
    return out


class Vectors:
    """One vector per layer in `layers`, added to the layer's output at every position, for each of n sequences of a
    batch (n = 1 at inference: the sum of the passages' vectors)."""

    def __init__(self, model, layers, n=1, value=None):
        self.rows = None  # which of the n vector sets each sequence of the batch gets (default: sequence i gets set i)
        w = model.get_input_embeddings().weight
        self.v = torch.nn.Parameter(torch.zeros(n, len(layers), w.shape[1], device=w.device, dtype=torch.float32))
        if value is not None: self.v.data.copy_(value.to(w.device).reshape(self.v.shape))
        self.handles = [model.model.layers[l].register_forward_hook(self.hook(i)) for i, l in enumerate(layers)]

    def hook(self, i):
        def f(module, inputs, output):
            v = self.v[:, i] if self.rows is None else self.v[self.rows, i]
            return (output[0] + v.unsqueeze(1).to(output[0].dtype),) + tuple(output[1:])
        return f

    def remove(self):
        for h in self.handles: h.remove()


def base_first_answer(model, prompts, batch=32):
    """Log-probabilities of the unchanged model for the first answer token after each prompt (prompts x vocabulary, CPU)."""
    out = []
    for i in range(0, len(prompts), batch):
        seqs = prompts[i:i + batch]; T = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (T - len(s)) for s in seqs], device=model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs], device=model.device)
        with torch.no_grad():
            hid = model.model(input_ids=ids, attention_mask=mask)[0]
            out.append(model.lm_head(hid[torch.arange(len(seqs)), torch.tensor([len(s) - 1 for s in seqs])]).float().log_softmax(-1).half().cpu())
    return torch.cat(out)


def train_vectors(model, tokenizer, exs, layers, lr, snaps, max_tokens, log=print, contrast=0, weight=1.0, groups=None, seed=42):
    """exs: per passage its examples [(ids, labels)]. Each passage has its own vectors and is trained as in vectors.py
    (AdamW, one example per step, fixed order, vectors from zero). Passages are trained together, up to `max_tokens`
    padded tokens per forward pass: the loss is the sum of the passages' losses, so every passage's vectors get the
    gradient of its own example only, and AdamW works element-wise; the result is that of training them one by one.

    contrast > 0 (as experiments 10-15): every step adds, for each passage, `weight` x the mean KL divergence from the
    unchanged model to the model with the passage's vectors, at the first answer position of `contrast` questions
    drawn at random (fixed seed) from the training questions of passages of other groups (`groups`: per passage its
    PopQA question or wiki2026 document). The vectors should change the answers to their own questions only.
    Returns {epoch: tensor passages x layers x hidden} for the epochs in `snaps`, and mean first/last-step loss."""
    import random
    dev = model.device
    order = sorted(range(len(exs)), key=lambda p: (len(exs[p]), max(len(i) for i, _ in exs[p])))
    if contrast:
        rng = random.Random(seed)
        pool = [(p, ids[:next(j for j, l in enumerate(lab) if l != -100)]) for p in range(len(exs)) for ids, lab in exs[p]]  # prompts up to "The answer is"
        ref = base_first_answer(model, [s for _, s in pool])
        by_group = {}
        for j, (p, _) in enumerate(pool): by_group.setdefault(groups[p], []).append(j)
        others = {g: [j for h, js in by_group.items() if h != g for j in js] for g in by_group}
        clen = max(len(s) for _, s in pool)
    chunks, cur = [], []
    for p in order:
        longest = max(len(i) for i, _ in exs[p])
        cost = longest + contrast * clen if contrast else longest
        if cur and (len(exs[p]) != len(exs[cur[0]]) or (len(cur) + 1) * cost > max_tokens): chunks.append(cur); cur = []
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
                picks = [rng.sample(others[groups[p]], contrast) for p in chunk] if contrast else []
                cseqs = [pool[j][1] for js in picks for j in js]
                T = max(len(i) for i in [s for s, _ in seqs] + cseqs)
                ids = torch.tensor([i + [0] * (T - len(i)) for i in [s for s, _ in seqs] + cseqs], device=dev)
                mask = torch.tensor([[1] * len(i) + [0] * (T - len(i)) for i in [s for s, _ in seqs] + cseqs], device=dev)
                lab = torch.tensor([l + [-100] * (T - len(l)) for _, l in seqs], device=dev)
                vec.rows = torch.tensor(list(range(n)) + [b for b in range(n) for _ in range(contrast)], device=dev)
                hid = model.model(input_ids=ids, attention_mask=mask)[0]
                hd = hid.detach().requires_grad_(True)   # the output layer one sequence at a time (its logits are large)
                grad, losses = torch.zeros_like(hd), []
                for b in range(n):
                    pos = (lab[b, 1:] != -100).nonzero().squeeze(1)
                    loss = torch.nn.functional.cross_entropy(model.lm_head(hd[b, pos]).float(), lab[b, pos + 1])
                    losses.append(loss.item())
                    if contrast:
                        r = [n + b * contrast + c for c in range(contrast)]
                        logq = model.lm_head(hd[r, [len(cseqs[x - n]) - 1 for x in r]]).float().log_softmax(-1)
                        logp = ref[picks[b]].to(dev).float()
                        loss = loss + weight * (logp.exp() * (logp - logq)).sum(-1).mean()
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


def lora_base(rank, alpha, seed=42):
    root = os.path.expanduser("~/PRAG" if seed == 42 else f"~/PRAG_seed{seed}")
    path = os.path.join(root, "offline", M, f"rank={rank}_alpha={alpha}", "base_weight")
    assert os.path.exists(os.path.join(path, "adapter_model.safetensors")), f"no starting weights {path}"
    return path


def train_lora(model, tokenizer, aug, init, lr, snaps, save_dirs):
    """PRAG's encode.train for one passage (same data, loader, optimiser and order), saving the LoRA after each epoch
    in `snaps` to save_dirs[epoch]. Returns the model without the LoRA, and the first and last loss."""
    import encode, encode_nopad  # encode_nopad: padding to the longest example instead of 3,000 tokens
    from peft import PeftModel
    prompt_ids = encode.get_train_data(M, [aug], tokenizer, ARGS)
    loader = torch.utils.data.DataLoader(encode.TrainingData(prompt_ids, tokenizer), batch_size=1, shuffle=False,
                                         collate_fn=encode.TrainingDataCollator(tokenizer, model.device))
    model = PeftModel.from_pretrained(model, init, is_trainable=True)
    model.is_parallelizable = True
    model.model_parallel = True
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    losses = []
    for epoch in range(1, max(snaps) + 1):
        for batch in loader:
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch in snaps:
            os.makedirs(save_dirs[epoch], exist_ok=True)
            model.save_pretrained(save_dirs[epoch])
    model = model.unload()
    return model, losses[0], losses[-1]


def check_lora_keys(path):
    """PRAG's nested-key bug (README): such LoRAs load without error and without effect."""
    from safetensors.torch import load_file
    keys = list(load_file(os.path.join(path, "adapter_model.safetensors")))
    assert keys and not any("base_model.model.base_model" in k for k in keys), f"nested LoRA keys in {path}"
