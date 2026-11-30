"""
Runs PRAG's official src/encode.py (commit 43d7e14) with one change: training examples are padded to the longest
example of the passage instead of to 3,000 tokens. The official code pads on the right with attention mask 0 and
label -100; under causal attention the real tokens never see the padding, so loss and gradients are the same, but
3,000 x 3,000 attention matrices per layer don't fit on a 16 GB GPU. check_nopad.py tests the equivalence.
PRAG_PAD_TO=<n> pads to n tokens instead (for that test). Arguments as encode.py.

PRAG_GRAD_CKPT=1 additionally turns on gradient checkpointing (activations of the layers are recomputed in the
backward pass instead of stored; same gradients, less memory). Needed for the chain-of-thought datasets, whose
examples of up to 1,185 tokens don't fit on 16 GB otherwise. check_ckpt.py tests the equivalence.
"""
import argparse, os, sys
sys.path.insert(0, os.path.expanduser("~/PRAG/src"))
import encode


class TrainingDataNoPad(encode.TrainingData):
    def __init__(self, prompt_ids, tokenizer, max_length=3000):
        longest = max(len(p) for p in prompt_ids)
        assert longest <= max_length, f"example of {longest} tokens would be truncated by the official code"
        super().__init__(prompt_ids, tokenizer, max_length=int(os.environ.get("PRAG_PAD_TO", longest)))


encode.TrainingData = TrainingDataNoPad


_PeftModel = encode.PeftModel


class PeftModelCkpt(_PeftModel):
    @classmethod
    def from_pretrained(cls, model, *a, **k):
        model = _PeftModel.from_pretrained(model, *a, **k)
        if os.environ.get("PRAG_GRAD_CKPT") == "1":
            # non-reentrant: gradients reach the LoRA weights although the input embeddings need no gradient
            model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()  # transformers checkpoints only in training mode; the model has no dropout (asserted)
            assert not any(m.p > 0 for m in model.modules() if m.__class__.__name__ == "Dropout")
        else:
            model.base_model.model.gradient_checkpointing_disable()
        return model


_orig_train = encode.train


def train(*a, **k):
    orig = encode.PeftModel
    encode.PeftModel = PeftModelCkpt
    try:
        return _orig_train(*a, **k)
    finally:
        encode.PeftModel = orig


encode.train = train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()  # the arguments of encode.py
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data_type", type=str)
    parser.add_argument("--with_cot", action="store_true")
    parser.add_argument("--sample", type=int, default=-1)
    parser.add_argument("--augment_model", type=str, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    args = parser.parse_args()
    assert args.lora_rank and args.lora_alpha, "No config for LoRA"
    if args.augment_model is None:
        args.augment_model = args.model_name
    print(args)
    encode.main(args)
