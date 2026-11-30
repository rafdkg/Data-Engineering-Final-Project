"""Label every row of the Project 6 tasks once with an open LLM (Qwen) through vLLM, offline.

One prompt per row, the same templates as the Gemini calibration (prompts/<task>.txt), greedy
decoding (temperature 0), answers parsed to 1 / 0 (-1 = unparseable). Work is written in shards,
so a requeued or restarted job continues where it stopped.

Outputs (out/<tag>/):
  <task>/shard_XXXXXXX.jsonl   row, answer, label, prompt/answer token counts
  labels_<task>.npy            int8 per row of the task's texts.jsonl (-1 = unparseable)
  summary.json                 rows, label counts, tokens, throughput, settings

  python repro/label_vllm.py --model /scratch/$USER/p6_llm/models/Qwen2.5-14B-Instruct --tag qwen2.5-14b
  python repro/label_vllm.py --fake --tag test --limit 300      # logic test without a GPU or vLLM

A full run (no --limit) also writes labels_llm_<tag>.npy and tok_llm_<tag>.npy into each task's
data folder, where run_repro.py --labeler llm --llm-tag <tag> reads them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(HERE.parent.glob("Data-Engineering-Final-Project-*"))
DATA = REPO / "data"
# task -> folder holding its texts.jsonl (jigsaw_severe uses the jigsaw_threat comments)
TASKS = {"lts_shark": "lts_shark", "toxic_conv": "toxic_conv", "jigsaw_threat": "jigsaw_threat", "jigsaw_severe": "jigsaw_threat"}
MAX_CHARS = 2000  # same truncation as the Gemini labeler


def parse(answer: str) -> int:
    a = answer.strip().lower().strip(".:*\"' \n")
    if a.startswith("not a relevant") or a.startswith("no"):
        return 0
    if a.startswith("relevant animal") or a.startswith("yes"):
        return 1
    return -1


def load_texts(src: str) -> list[str]:
    with open(DATA / src / "texts.jsonl", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


class FakeLLM:
    """Stands in for vLLM in --fake mode: deterministic yes/no from a hash of the prompt."""

    class _O:
        def __init__(self, p):
            h = int(hashlib.md5(p.encode()).hexdigest(), 16)
            self.prompt_token_ids = list(range(len(p) // 4))
            ans = "yes" if h % 10 == 0 else "no"
            self.outputs = [type("C", (), {"text": ans, "token_ids": [1]})()]

    def generate(self, prompts, sp=None, use_tqdm=False):
        return [self._O(p) for p in prompts]


def build_prompts(tok, tmpl, texts, idx, max_prompt_tokens=None):
    """Chat prompts for rows idx. Texts are cut to MAX_CHARS; a row whose prompt is still longer than
    max_prompt_tokens (emoji / non-Latin text: many tokens per character) has its text cut further, at a
    token boundary. Returns (prompts, number of rows cut by tokens)."""
    cut = [texts[i][:MAX_CHARS] for i in idx]
    if tok is None:
        return [tmpl.replace("{text}", c) for c in cut], 0
    # Qwen3 thinks by default: turn it off so the answer is the first tokens (and not a long <think> block)
    kw = {"enable_thinking": False} if "qwen3" in (getattr(tok, "name_or_path", "") or "").lower() else {}

    def chat(c):
        return tok.apply_chat_template([{"role": "user", "content": tmpl.replace("{text}", c)}], tokenize=False,
                                       add_generation_prompt=True, **kw)

    prompts = [chat(c) for c in cut]
    n_cut = 0
    if max_prompt_tokens:
        lens = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
        for j, L in enumerate(lens):
            if L <= max_prompt_tokens:
                continue
            ids = tok(cut[j], add_special_tokens=False)["input_ids"]
            keep = max(0, len(ids) - (L - max_prompt_tokens) - 16)
            while True:
                prompts[j] = chat(tok.decode(ids[:keep]))
                if keep == 0 or len(tok(prompts[j], add_special_tokens=False)["input_ids"]) <= max_prompt_tokens:
                    break
                keep = max(0, keep - 64)
            n_cut += 1
    return prompts, n_cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="local model directory (downloaded by the setup job)")
    ap.add_argument("--tag", required=True, help="output folder name, e.g. qwen2.5-14b")
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--shard", type=int, default=20000)
    ap.add_argument("--limit", type=int, help="label only the first N rows per task (testing)")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--no-smoke", action="store_true", help="skip the 128-row parse check per task")
    ap.add_argument("--fake", action="store_true", help="no vLLM: test the bookkeeping only")
    args = ap.parse_args()

    out_root = HERE / "llm_out" / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    if args.fake:
        llm, tok, sp = FakeLLM(), None, None
    else:
        from vllm import LLM, SamplingParams
        llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len,
                  gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, seed=0)
        tok = llm.get_tokenizer()
        sp = SamplingParams(temperature=0.0, max_tokens=8)
    max_prompt = None if args.fake else args.max_model_len - 8 - 8  # room for the 8 answer tokens
    t_load = time.time() - t_load
    print(f"MODEL_LOADED {args.model} in {t_load:.0f}s", flush=True)

    tmpls = {t: (HERE / "prompts" / f"{t}.txt").read_text(encoding="utf-8") for t in args.tasks}
    texts = {}
    for t in args.tasks:
        if TASKS[t] not in texts:
            texts[TASKS[t]] = load_texts(TASKS[t])

    # smoke check: the model must answer in the expected format before we spend hours on it
    if not args.no_smoke:
        for t in args.tasks:
            T = texts[TASKS[t]]
            idx = list(range(min(128, len(T))))
            outs = llm.generate(build_prompts(tok, tmpls[t], T, idx, max_prompt)[0], sp, use_tqdm=False)
            ans = [o.outputs[0].text for o in outs]
            ok = np.mean([parse(a) >= 0 for a in ans])
            print(f"SMOKE {t}: parse rate {ok:.3f}; first answers {[a.strip() for a in ans[:6]]}", flush=True)
            if ok < 0.9:
                raise SystemExit(f"SMOKE_FAILED {t}: only {ok:.0%} of answers parse; stopping before the full run")

    summary = {"model": args.model, "tag": args.tag, "model_load_s": t_load, "tasks": {}}
    for t in args.tasks:
        T = texts[TASKS[t]]
        n = len(T) if not args.limit else min(args.limit, len(T))
        (out_root / t).mkdir(exist_ok=True)
        t_task = time.time()
        new_rows = 0
        cut_file = out_root / t / "token_cut_rows.json"  # rows whose text was cut to fit, per shard
        cuts = json.loads(cut_file.read_text()) if cut_file.exists() else {}
        for s0 in range(0, n, args.shard):
            f = out_root / t / f"shard_{s0:07d}.jsonl"
            if f.exists():
                continue
            idx = list(range(s0, min(n, s0 + args.shard)))
            t0 = time.time()
            prompts, n_cut = build_prompts(tok, tmpls[t], T, idx, max_prompt)
            if n_cut:
                print(f"TOKEN_CUT {t} rows {s0}-{idx[-1]}: {n_cut} long rows cut to fit {args.max_model_len} tokens", flush=True)
            cuts[str(s0)] = n_cut
            cut_file.write_text(json.dumps(cuts))
            outs = llm.generate(prompts, sp, use_tqdm=False)
            dt = time.time() - t0
            tmp = f.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as g:
                for i, o in zip(idx, outs):
                    a = o.outputs[0].text
                    g.write(json.dumps({"row": i, "answer": a, "label": parse(a), "tok_in": len(o.prompt_token_ids),
                                        "tok_out": len(o.outputs[0].token_ids)}, ensure_ascii=False) + "\n")
            os.replace(tmp, f)
            new_rows += len(idx)
            print(f"SHARD {t} rows {s0}-{idx[-1]} done in {dt:.0f}s ({len(idx) / max(dt, 1e-9):.0f} rows/s)", flush=True)
        # compile the task from all shards
        lab = np.full(n, -1, dtype=np.int8)
        toks = np.zeros((n, 2), dtype=np.int32)  # per row: prompt tokens, answer tokens
        tok_in = tok_out = 0
        for f in sorted((out_root / t).glob("shard_*.jsonl")):
            with open(f, encoding="utf-8") as g:
                for line in g:
                    r = json.loads(line)
                    if r["row"] < n:
                        lab[r["row"]] = r["label"]
                        toks[r["row"]] = (r["tok_in"], r["tok_out"])
                        tok_in += r["tok_in"]
                        tok_out += r["tok_out"]
        missing = int((lab == -1).sum())
        np.save(out_root / f"labels_{t}.npy", lab)
        if not args.limit:  # full run: install into the task's data folder for the experiments
            np.save(DATA / t / f"labels_llm_{args.tag}.npy", lab)
            np.save(DATA / t / f"tok_llm_{args.tag}.npy", toks)
        # quality against human labels (gold where it exists; Shark: expert test ads + shipped labels)
        y = np.load(DATA / t / "y.npy")[:n]
        q = {}
        known = y >= 0
        if known.any():
            yk, lk = y[known], np.where(lab[known] < 0, 0, lab[known])
            tp, fp, fn = int(((yk == 1) & (lk == 1)).sum()), int(((yk == 0) & (lk == 1)).sum()), int(((yk == 1) & (lk == 0)).sum())
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            q["vs_gold"] = {"rows": int(known.sum()), "precision": pr, "recall": rc,
                            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "accuracy": float((yk == lk).mean())}
        ls = DATA / t / "labels_lts_label.npy"
        if ls.exists():
            ref = np.load(ls)[:n]
            m = ref >= 0
            lk = np.where(lab[m] < 0, 0, lab[m])
            q["vs_shipped_labels"] = {"rows": int(m.sum()), "agreement": float((ref[m] == lk).mean()),
                                      "recall": float(lk[ref[m] == 1].mean()), "fpr": float(lk[ref[m] == 0].mean())}
        summary["tasks"][t] = {"rows": n, "positive": int((lab == 1).sum()), "negative": int((lab == 0).sum()),
                               "unparsed_or_missing": missing, "tok_in": tok_in, "tok_out": tok_out,
                               "rows_cut_to_fit_tokens": int(sum(cuts.values())), "max_model_len": args.max_model_len,
                               "new_rows_this_run": new_rows, "seconds_this_run": time.time() - t_task, "quality": q}
        print(f"TASK_DONE {t}: {json.dumps(summary['tasks'][t])}", flush=True)
    for t, v in summary["tasks"].items():
        v["llm_seconds_per_row_batched"] = v["seconds_this_run"] / max(v["new_rows_this_run"], 1) if v["new_rows_this_run"] else None
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("ALL_DONE", out_root, flush=True)


if __name__ == "__main__":
    main()
