"""Rebuild the LLM-written search aids from the saved JSON, without a GPU or an LLM.

repro/gen_llm_assets.py asked Qwen2.5-14B-Instruct, once per task, for keywords and 20 synthetic positive
examples. Their text is saved in results/llm_assets/<tag>.json. This script writes, into each task's data
folder, the same three files gen_llm_assets.py wrote, so that keyword_llm, qsb_synth and qsb_switch can run:

  keywords_llm_<tag>.txt   synth_pos_<tag>.jsonl   synth_emb_<tag>.npy (MiniLM-L6, normalised)

Run it from code/ after nhs.embed:  python repro/restore_llm_assets.py
The embeddings are recomputed on your machine; on a CPU they can differ from the A100's in the last float
digits, which can change a tie in the seed order (see code/README.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
sys.path[:0] = [str(HERE), str(REPO)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-14b")
    ap.add_argument("--assets", default=str(HERE.parent.parent / "results" / "llm_assets" / "qwen2.5-14b.json"))
    args = ap.parse_args()
    from nhs import embed as E
    from nhs.paths import DATA

    a = json.loads(Path(args.assets).read_text(encoding="utf-8"))
    enc = E.get_encoder()
    for t, v in a["tasks"].items():
        d = DATA / t
        if not d.exists():
            print(f"skip {t}: {d} not prepared")
            continue
        (d / f"keywords_llm_{args.tag}.txt").write_text(f"# written by {a['model']} from the labelling definition\n" + "\n".join(v["keywords"]) + "\n", encoding="utf-8")
        with open(d / f"synth_pos_{args.tag}.jsonl", "w", encoding="utf-8") as f:
            for s in v["synthetic"]:
                f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
        np.save(d / f"synth_emb_{args.tag}.npy", E.encode(enc, v["synthetic"], 64, progress=False).astype(np.float32))
        print(f"{t}: {len(v['keywords'])} keywords, {len(v['synthetic'])} synthetic positives")


if __name__ == "__main__":
    main()
