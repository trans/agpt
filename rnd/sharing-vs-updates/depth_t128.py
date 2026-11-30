"""The full trie's saving and random batches' at T = 16, 32, 64 and 128 on Tiny Shakespeare.

corpus_size.py's measure() with depths to 128 (CPU, under 100 MB, a minute). Writes depth_t128.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corpus_size as cs  # noqa: E402

cs.DMAX = 128
cs.TS = (16, 32, 64, 128)
cs.REPEAT_DEPTHS = (16, 32, 64, 128)
r = cs.measure(np.frombuffer(cs.SHAKE.read_bytes(), dtype=np.uint8), "tiny-shakespeare")
(HERE / "depth_t128.json").write_text(json.dumps(r, indent=1) + "\n")
print("wrote", HERE / "depth_t128.json")
