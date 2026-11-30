"""Time the one-time table preparation each method needs, on this machine (RTX 4060 / CPU):
MiniLM-L6 embedding of every row (Chung, QSB) and bert-base-uncased inference throughput."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
sys.path[:0] = [str(HERE), str(REPO)]
from nhs.tasks import load_texts  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

out = {}
for src in ["lts_shark", "toxic_conv", "jigsaw_threat"]:
    texts = load_texts(src)
    res = {"n_rows": len(texts)}
    for dev in ["cuda", "cpu"]:
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
        sub = texts if dev == "cuda" else texts[:5000]
        m.encode(sub[:256], batch_size=256)  # warm-up
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        m.encode(sub, batch_size=256, normalize_embeddings=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        res[f"minilm_{dev}_s_full_table"] = dt * len(texts) / len(sub)
        res[f"minilm_{dev}_rows_per_s"] = len(sub) / dt
        del m
    out[src] = res
    print(src, json.dumps(res), flush=True)
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "embed_timing.json").write_text(json.dumps(out, indent=1))
