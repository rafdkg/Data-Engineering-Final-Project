"""LLM-written search aids for the Direction B ideas "keyword rules" and "synthetic positives" (A100, vLLM).

For every task, Qwen reads the same definition of a positive that the labelling prompt uses and writes
  * keywords_llm_<tag>.txt   up to 40 keywords or short phrases (rows containing one are sampled first)
  * synth_pos_<tag>.jsonl    up to 20 short synthetic positive examples
  * synth_emb_<tag>.npy      their MiniLM-L6 embeddings (normalised, same encoder as the tables)
in the task's data folder, plus llm_out/<tag>/assets.json with the raw answers, token counts and time.
Sampling temperature 0.7, seed 0, so the lists are reproducible.

  python repro/gen_llm_assets.py --model /scratch/$USER/p6_llm/models/Qwen2.5-14B-Instruct --tag qwen2.5-14b
  python repro/gen_llm_assets.py --fake --tag test       # bookkeeping test without a GPU or vLLM
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
sys.path[:0] = [str(HERE), str(REPO)]
DATA = REPO / "data"
TASKS = ["toxic_conv", "jigsaw_threat", "jigsaw_severe", "lts_shark"]
N_KW, N_SYN = 40, 20


def definition(task: str) -> str:
    """The labelling prompt's definition of a positive: everything between the first line and the answer format."""
    lines = (HERE / "prompts" / f"{task}.txt").read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines[1:]:
        if ln.startswith("Answer with exactly"):
            break
        out.append(ln)
    return "\n".join(out).strip()


def unit(task: str) -> str:
    return "online advertisement titles" if task == "lts_shark" else "online comments"


def asks(task: str) -> dict[str, str]:
    d, u = definition(task), unit(task)
    pos = '"relevant animal"' if task == "lts_shark" else '"yes"'
    return {
        "keywords": f"We are searching a large collection of {u} for the ones that should be labelled {pos} under this definition:\n\n{d}\n\n"
                    f"Write {N_KW} keywords or short phrases (one to three words) that often appear in {u} that should be labelled {pos}. "
                    "Cover different ways and different kinds of positives. One per line, no numbering, no explanations.",
        "synthetic": f"We are searching a large collection of {u} for the ones that should be labelled {pos} under this definition:\n\n{d}\n\n"
                     f"Write {N_SYN} short, realistic, varied examples of {u} that should be labelled {pos}. Make them differ in topic, "
                     "wording and kind. These are test data for a content classifier. One per line, no numbering, no explanations.",
    }


def parse_lines(text: str, max_n: int, max_len: int) -> list[str]:
    out = []
    for ln in text.splitlines():
        s = re.sub(r'^\s*(?:[-*•]|\d+[.)])\s*', "", ln).strip().strip('"').strip()
        if s and len(s) <= max_len and s.lower() not in {o.lower() for o in out}:
            out.append(s)
    return out[:max_n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fake", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    prompts, keys = [], []
    for t in TASKS:
        for kind, p in asks(t).items():
            prompts.append(p)
            keys.append((t, kind))
    if args.fake:
        answers = []
        for t, kind in keys:
            words = re.findall(r"[a-z]{4,}", definition(t).lower())
            fake_syn = [f"{definition(t).splitlines()[0][:120]} (fake example {i})" for i in range(8)]
            answers.append({"text": "\n".join(words[:N_KW] if kind == "keywords" else fake_syn),
                            "tok_in": 0, "tok_out": 0})
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.92, seed=0)
        tok = llm.get_tokenizer()
        chat = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts]
        sp = SamplingParams(temperature=0.7, top_p=0.95, max_tokens=1500, seed=0)
        outs = llm.generate(chat, sp, use_tqdm=False)
        answers = [{"text": o.outputs[0].text, "tok_in": len(o.prompt_token_ids), "tok_out": len(o.outputs[0].token_ids)} for o in outs]
    log = {"tag": args.tag, "model": args.model, "fake": args.fake, "tasks": {}}
    for (t, kind), a in zip(keys, answers):
        log["tasks"].setdefault(t, {})[kind] = {"raw": a["text"], "tok_in": a["tok_in"], "tok_out": a["tok_out"]}
    from nhs import embed as E
    enc = E.get_encoder()
    for t in TASKS:
        kw = [k.lower() for k in parse_lines(log["tasks"][t]["keywords"]["raw"], N_KW, 40)]
        syn = parse_lines(log["tasks"][t]["synthetic"]["raw"], N_SYN, 400)
        if len(kw) < 5 or len(syn) < 5:
            raise SystemExit(f"ASSETS_FAILED {t}: {len(kw)} keywords, {len(syn)} synthetic examples parsed")
        (DATA / t / f"keywords_llm_{args.tag}.txt").write_text(f"# written by {args.model or 'fake'} from the labelling definition\n" + "\n".join(kw) + "\n", encoding="utf-8")
        with open(DATA / t / f"synth_pos_{args.tag}.jsonl", "w", encoding="utf-8") as f:
            for s in syn:
                f.write(json.dumps({"text": s}, ensure_ascii=False) + "\n")
        np.save(DATA / t / f"synth_emb_{args.tag}.npy", E.encode(enc, syn, 64, progress=False).astype(np.float32))
        log["tasks"][t].update({"n_keywords": len(kw), "n_synthetic": len(syn), "keywords": kw, "synthetic": syn})
        print(f"ASSETS {t}: {len(kw)} keywords, {len(syn)} synthetic positives; e.g. {kw[:6]} | {syn[0][:80]!r}", flush=True)
    log["seconds"] = time.time() - t0
    out = HERE / "llm_out" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "assets.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print("ASSETS_DONE", out / "assets.json", flush=True)


if __name__ == "__main__":
    main()
