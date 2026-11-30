"""Real Gemini calls on a stratified sample of each task, within the free-tier quota.

Measures, per task: tokens per call (prompt + output) as a function of text length, latency per
call, and agreement of Gemini labels with the reference labels. One row per call, same prompt
templates as the experiments. Paced to stay under the per-minute quota; stops cleanly when the
daily quota is exhausted (everything answered so far is kept in the SQLite cache).

  GEMINI_KEY_FILE=... GEMINI_MODEL=gemini-3.5-flash-lite python gemini_calib.py --per-task 150 --rpm 12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(next(HERE.parent.glob("Data-Engineering-Final-Project-*")))]
import gemini as G  # noqa: E402

TASKS = [("lts_shark", "lts_label"), ("jigsaw_threat", "gold"), ("jigsaw_severe", "gold"), ("toxic_conv", "gold")]


def call_paced(prompt, key):
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 8, "thinkingConfig": {"thinkingLevel": "minimal"}},
        "safetySettings": G.SAFETY,
    }).encode()
    while True:
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(G.URL.format(model=G.MODEL), data=body,
                                         headers={"x-goog-api-key": key, "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            lat = time.perf_counter() - t0
            u = d.get("usageMetadata", {})
            cand = (d.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
            return {"answer": text, "finish": cand.get("finishReason", d.get("promptFeedback", {}).get("blockReason", "")),
                    "tok_in": int(u.get("promptTokenCount", 0)),
                    "tok_out": int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)),
                    "latency": lat}
        except urllib.error.HTTPError as e:
            raw = e.read().decode(errors="ignore")
            if e.code == 429:
                if "PerDay" in raw:
                    raise SystemExit("daily free-tier quota exhausted; stopping (cache kept)")
                time.sleep(15)
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(10)
                continue
            raise RuntimeError(f"HTTP {e.code}: {raw[:200]}")
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=150)
    ap.add_argument("--rpm", type=float, default=12)
    args = ap.parse_args()
    from nhs.tasks import build_context
    key = G._key()
    cache = G.Cache()
    plan = []
    for task, ls in TASKS:
        ctx = build_context(task, None, 0, label_source=ls)
        rng = np.random.default_rng(2026)
        lab = ctx.labels
        pos = np.flatnonzero(lab == 1)
        neg = np.flatnonzero(lab == 0)
        n_pos = min(len(pos), args.per_task // 2)
        rows = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, args.per_task - n_pos, replace=False)])
        rows = rng.permutation(rows)
        tmpl = G.template(task)
        th = hashlib.sha1(tmpl.encode()).hexdigest()[:8]
        have = cache.get(task, th, ctx.idx[rows])
        plan += [(task, th, tmpl, ctx.texts[i], int(ctx.idx[i])) for i in rows if int(ctx.idx[i]) not in have]
    # interleave tasks so a quota stop leaves every task with some data
    by = {}
    for p in plan:
        by.setdefault(p[0], []).append(p)
    order = [x for grp in zip(*by.values()) for x in grp] if by else []
    rest = [p for p in plan if p not in set(order)] if len(order) < len(plan) else []
    order += rest
    print(f"{len(order)} calls to make with {G.MODEL} at <= {args.rpm} rpm", flush=True)
    gap = 60.0 / args.rpm
    for n, (task, th, tmpl, text, orig) in enumerate(order, 1):
        t0 = time.time()
        r = call_paced(tmpl.replace("{text}", text[: G.MAX_CHARS]), key)
        r["label"] = G.parse(r["answer"])
        cache.put(task, th, {orig: r})
        if n % 20 == 0:
            print(f"{n}/{len(order)}", flush=True)
        time.sleep(max(0.0, gap - (time.time() - t0)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
