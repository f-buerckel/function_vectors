import os
# PRAG_ROOT: another root for offline/ and output/ (runs with other LoRA starting weights); it must link to data_aug and src.
ROOT_DIR = os.environ.get("PRAG_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
