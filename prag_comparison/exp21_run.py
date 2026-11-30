"""Experiment 21: experiment 20's training and answering code (exp20_train.py, exp20_eval.py, exp20_common.py,
unchanged) on Qwen3-4B instead of Qwen2.5-1.5B. This wrapper sets the model before that code runs:

- model "qwen3-4b" = Qwen/Qwen3-4B, data and results under ~/exp21;
- base weights in bfloat16 (PRAG: float32, which needs 16 GB for the weights alone); trained LoRA weights and
  vectors stay float32 (checked in `base` and at the start of training);
- Qwen3's chat template with thinking switched off (enable_thinking=False), so the prompt ends with an empty
  <think></think> block before PRAG's "The answer is".

Usage (PY = ~/venvs/q3/bin/python, transformers 4.51.3):
  $PY exp21_run.py base                     LoRA starting weights (PRAG's LoRA: rank 2, alpha 32, seed 42)
  $PY exp21_run.py train <exp20_train.py arguments>
  $PY exp21_run.py eval  <exp20_eval.py arguments>
"""
import os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/PRAG/src")); sys.path.insert(0, HERE)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import exp20_common as c, utils

HF = "Qwen/Qwen3-4B"
c.M = "qwen3-4b"
c.E = os.path.expanduser("~/exp21")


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
    print(f"model {HF}, {model.config.num_hidden_layers} layers, hidden {model.config.hidden_size}, "
          f"{next(model.parameters()).dtype}; prompt ends with {probe[-40:]!r}", flush=True)
    return model, tokenizer, gen


utils.get_model = get_model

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
else:
    raise SystemExit(__doc__)
