"""Experiment 32, download (login node, no GPU): the encoder half of the public Qwen3-8B transcoders
(huggingface.co/mwhanna/qwen3-8b-transcoders, 163,840 features per layer, trained by others on the MLP's input and output).
Each layer file holds W_dec, then W_enc, b_dec, b_enc; an HTTP range request fetches everything after W_dec (1.34 GB
instead of 2.68 GB per layer, 48 GB for 36 layers). One layer (--full, default 18) is fetched whole for the
reconstruction check. Written as normal safetensors files layer_<l>.safetensors; finished layers are skipped.
Usage: python exp32_fetch.py --out $WORK/transcoders/qwen3-8b [--layers 0 1 ...] [--full 18]"""
import argparse, json, os, struct, time
from concurrent.futures import ThreadPoolExecutor
import requests

SHA = "41287db9e56b6dc1f46d03097b8acf4501571ab9"
URL = "https://huggingface.co/mwhanna/qwen3-8b-transcoders/resolve/" + SHA + "/layer_{}.safetensors"
p = argparse.ArgumentParser()
p.add_argument("--out", required=True); p.add_argument("--layers", type=int, nargs="+", default=list(range(36)))
p.add_argument("--full", type=int, default=18); p.add_argument("--workers", type=int, default=4)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)


def get(url, lo, hi, **kw):
    r = requests.get(url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=120, **kw)
    r.raise_for_status(); assert r.status_code == 206, f"no range support: {r.status_code}"
    return r


def fetch(l):
    f = f"{a.out}/layer_{l}.safetensors"
    if os.path.exists(f): return f"{l}: exists"
    url, t0 = URL.format(l), time.time()
    n = struct.unpack("<Q", get(url, 0, 7).content)[0]
    head = json.loads(get(url, 8, 8 + n - 1).content); head.pop("__metadata__", None)
    want = head if l == a.full else {k: v for k, v in head.items() if k != "W_dec"}
    lo, hi = min(v["data_offsets"][0] for v in want.values()), max(v["data_offsets"][1] for v in want.values())
    assert sum(v["data_offsets"][1] - v["data_offsets"][0] for v in want.values()) == hi - lo, f"layer {l}: tensors not contiguous"
    new = json.dumps({k: {**v, "data_offsets": [x - lo for x in v["data_offsets"]]} for k, v in want.items()}).encode()
    new += b" " * (-len(new) % 8)
    tmp = f + ".part"; start = 8 + len(new)
    if not os.path.exists(tmp):
        with open(tmp, "wb") as o: o.write(struct.pack("<Q", len(new)) + new)
    for attempt in range(20):   # resumes at the bytes already written
        done = os.path.getsize(tmp) - start
        if done == hi - lo: break
        try:
            with get(url, 8 + n + lo + done, 8 + n + hi - 1, stream=True) as r, open(tmp, "ab") as o:
                for c in r.iter_content(1 << 22): o.write(c)
        except requests.RequestException as e:
            print(f"layer {l}: {e}; resuming", flush=True); time.sleep(5)
    assert os.path.getsize(tmp) - start == hi - lo, f"layer {l} incomplete"
    os.rename(tmp, f)
    return f"{l}: {(hi - lo) / 1e9:.2f} GB in {time.time() - t0:.0f} s"


with ThreadPoolExecutor(a.workers) as ex:
    for m in ex.map(fetch, a.layers): print("layer", m, flush=True)
