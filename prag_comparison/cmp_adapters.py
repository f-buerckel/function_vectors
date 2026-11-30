import sys
from safetensors.torch import load_file
for p in sys.argv[1:]:
    a = load_file(p); ks = sorted(a)
    nB = sum(a[k].norm().item()**2 for k in ks if 'lora_B' in k)**.5
    print(p[-60:], '| keys', len(ks), '| first', ks[0], '| norm lora_B', round(nB, 4))
