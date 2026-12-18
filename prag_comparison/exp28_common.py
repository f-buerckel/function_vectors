"""Experiment 28, shared code on top of exp27_common.py: a LoRA "item" with the same interface as Mem (kind L: the
LoRA is injected into the model by PEFT, so the plain forward pass carries it), and greedy answering that returns the
token ids (answers are generated to 40 tokens and scored at 20 and at 40)."""
import torch
from exp27_common import Mem, answer_start   # noqa: F401  (re-exported)

MODELS = {"qwen3-4b": "Qwen/Qwen3-4B", "qwen3-8b": "Qwen/Qwen3-8B", "qwen3-14b": "Qwen/Qwen3-14B", "qwen3-32b": "Qwen/Qwen3-32B"}


class LoraMem:
    """Kind L: nothing of its own; the passage's LoRA is injected into self.model by PeftModel.from_pretrained."""
    kind = "L"

    def __init__(self, model):
        self.model, self.start = model, None

    def run(self, ids, mask=None, starts=None, cache=None):
        B = ids.shape[0]
        if mask is None: mask = torch.ones_like(ids)
        if cache is not None:
            mask = torch.cat([torch.ones(B, cache.get_seq_length(), dtype=mask.dtype, device=mask.device), mask], 1)
        out = self.model.model(input_ids=ids, attention_mask=mask, past_key_values=cache, use_cache=True)
        return out[0], out.past_key_values


def greedy_ids(mem, ids, max_new, eos, start=None):
    """exp27_common.greedy, returning the generated token ids (without the end token)."""
    dev = mem.model.device
    with torch.no_grad():
        h, c = mem.run(torch.tensor([ids], device=dev), starts=None if start is None else [start])
        out = []
        for _ in range(max_new):
            t = mem.model.lm_head(h[:, -1]).argmax(-1).item()
            if t in eos: break
            out.append(t)
            if len(out) == max_new: break
            h, c = mem.run(torch.tensor([[t]], device=dev), cache=c)
    return out
