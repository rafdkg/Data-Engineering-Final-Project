"""GPU prep on the A100, before the LLM labeling and the experiments.

1. Embed every table with MiniLM-L6 on the GPU (the one-time cost Chung and QSB pay), timed, and
   write repro/results/embed_timing.json in the format summarize/prep expect.
2. Pre-build the caches that several array jobs would otherwise create at the same time
   (document-term matrices for LDA, k-means clusters for every task / rate / seed).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
sys.path[:0] = [str(HERE), str(REPO)]

from run_repro import SETTINGS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    import torch
    from nhs import embed as E
    from nhs.tasks import _doc_term, build_context

    model = E.get_encoder()
    E.encode(model, ["warm up"] * 256, 256, progress=False)
    timing = {}
    for task in ["lts_shark", "toxic_conv", "jigsaw_threat", "jigsaw_severe"]:
        meta = E.load_meta(task)
        src = meta.get("emb_from") or task
        if src not in timing:
            texts = E.load_texts(src)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            emb = E.encode(model, texts, 256, progress=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            np.save(REPO / "data" / src / "emb_all-MiniLM-L6-v2.npy", emb)
            timing[src] = {"n_rows": len(texts), "minilm_cuda_s_full_table": dt, "minilm_cuda_rows_per_s": len(texts) / dt,
                           "gpu": torch.cuda.get_device_name(0)}
            print(f"EMBED {src}: {len(texts)} rows in {dt:.1f}s", flush=True)
        q = E.encode(model, [meta["query"]], 1, progress=False)[0]
        np.save(REPO / "data" / task / "query_emb_all-MiniLM-L6-v2.npy", q)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "embed_timing.json").write_text(json.dumps(timing, indent=1))
    del model
    torch.cuda.empty_cache()

    t0 = time.time()
    done_dtm = set()
    for task, pr in SETTINGS:
        for seed in args.seeds:
            ls = "lts_label" if task == "lts_shark" else "gold"
            ctx = build_context(task, pr, seed, label_source=ls)
            if ctx.emb_src not in done_dtm:
                _doc_term(ctx)
                done_dtm.add(ctx.emb_src)
            ctx.clusters("kmeans", 50)
        print(f"PREWARM {task} {pr} done ({time.time() - t0:.0f}s)", flush=True)
    print("PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
