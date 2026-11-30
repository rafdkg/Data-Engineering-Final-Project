"""Gemini labeler with a shared on-disk cache and per-call token accounting.

* One LLM call per row (as in both papers): prompt = task template with the row text.
* gemini-3.5-flash (2.5-flash, the model Chung et al. used, is closed to new keys), temperature 0, thinking off.
* Cache: SQLite keyed by (task, model, template hash, original row id). Every row the API has
  answered is stored with its token usage and latency, so a row bought by several methods or
  seeds is paid for once in money, but each method is *charged* its own tokens in the reports.
* The API key is read from GEMINI_API_KEY or from the file named in GEMINI_KEY_FILE; it is
  never printed or written anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DB = HERE / "cache" / "gemini_labels.sqlite"
MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_CHARS = 2000  # same truncation as nhs.llm_label
SAFETY = [{"category": c, "threshold": "BLOCK_NONE"} for c in (
    "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")]
# USD per 1M tokens, gemini-2.5-flash paid tier (text input / output incl. thinking).
PRICE = {"in": 0.30, "out": 2.50}


def _key() -> str:
    k = os.environ.get("GEMINI_API_KEY")
    if not k:
        k = Path(os.environ["GEMINI_KEY_FILE"]).read_text(encoding="utf-8").strip()
    return k


def template(task: str) -> str:
    return (HERE / "prompts" / f"{task}.txt").read_text(encoding="utf-8")


def parse(answer: str) -> int:
    a = answer.strip().lower().strip(".:*\"' ")
    if a.startswith("not a relevant") or a.startswith("no"):
        return 0
    if a.startswith("relevant animal") or a.startswith("yes"):
        return 1
    return -1


def call(prompt: str, key: str, retries: int = 8) -> dict:
    body = json.dumps({
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 8,
                             "thinkingConfig": {"thinkingBudget": 0}},
        "safetySettings": SAFETY,
    }).encode()
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
    delay = 2.0
    for attempt in range(retries):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(URL.format(model=MODEL), data=body, headers=headers)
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
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:200]!r}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt < retries - 1:
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            raise
    raise RuntimeError("unreachable")


class Cache:
    def __init__(self, path: Path = DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.Lock()
        con = self._con()
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""CREATE TABLE IF NOT EXISTS lab(task TEXT, model TEXT, th TEXT, row INTEGER,
                       label INTEGER, answer TEXT, finish TEXT, tok_in INTEGER, tok_out INTEGER,
                       latency REAL, PRIMARY KEY(task, model, th, row))""")
        con.commit()
        con.close()

    def _con(self):
        return sqlite3.connect(self.path, timeout=120)

    def get(self, task, th, rows) -> dict[int, tuple]:
        out = {}
        con = self._con()
        rows = [int(r) for r in rows]
        for s in range(0, len(rows), 900):
            chunk = rows[s:s + 900]
            q = f"SELECT row,label,tok_in,tok_out,latency FROM lab WHERE task=? AND model=? AND th=? AND row IN ({','.join('?' * len(chunk))})"
            for r in con.execute(q, (task, MODEL, th, *chunk)):
                out[int(r[0])] = r[1:]
        con.close()
        return out

    def put(self, task, th, recs):
        con = self._con()
        con.executemany("INSERT OR REPLACE INTO lab VALUES (?,?,?,?,?,?,?,?,?,?)",
                        [(task, MODEL, th, int(r), int(v["label"]), v["answer"], v["finish"],
                          v["tok_in"], v["tok_out"], v["latency"]) for r, v in recs.items()])
        con.commit()
        con.close()


class GeminiLabeler:
    """Drop-in replacement for nhs.labelers.Labeler that buys labels from Gemini.

    ``row_ids`` maps context rows to rows of the original table (ctx.idx), so subsets with
    different positive rates share one cache. Unparseable / blocked answers are counted and
    labeled 0 (the LLM did not say yes).
    """

    def __init__(self, task: str, texts, row_ids, workers: int = 32):
        self.task = task
        self.tmpl = template(task)
        self.th = hashlib.sha1(self.tmpl.encode()).hexdigest()[:8]
        self.texts = texts
        self.row_ids = np.asarray(row_ids, dtype=np.int64)
        self.cache = Cache()
        self.workers = workers
        self.key = None
        self.calls = 0
        self.tok_in = 0
        self.tok_out = 0
        self.lat = []          # API latency of every label charged to this labeler
        self.unparsed = 0
        self.api_new = 0       # rows actually sent to the API by this labeler (cache misses)

    def _fetch(self, ctx_rows):
        orig = self.row_ids[ctx_rows]
        have = self.cache.get(self.task, self.th, orig)
        miss = [(int(c), int(o)) for c, o in zip(ctx_rows, orig) if int(o) not in have]
        if miss:
            if self.key is None:
                self.key = _key()
            prompts = [self.tmpl.replace("{text}", self.texts[c][:MAX_CHARS]) for c, _ in miss]
            with ThreadPoolExecutor(self.workers) as ex:
                res = list(ex.map(lambda p: call(p, self.key), prompts))
            recs = {}
            for (c, o), r in zip(miss, res):
                lab = parse(r["answer"])
                r["label"] = lab if lab >= 0 else -1
                recs[o] = r
            self.cache.put(self.task, self.th, recs)
            self.api_new += len(miss)
            for o, r in recs.items():
                have[o] = (r["label"], r["tok_in"], r["tok_out"], r["latency"])
        return [have[int(o)] for o in orig]

    def label(self, idx) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        recs = self._fetch(idx)
        lab = np.array([r[0] for r in recs], dtype=np.int64)
        self.unparsed += int((lab < 0).sum())
        lab[lab < 0] = 0
        self.calls += len(idx)
        self.tok_in += sum(int(r[1]) for r in recs)
        self.tok_out += sum(int(r[2]) for r in recs)
        self.lat += [float(r[3]) for r in recs]
        return lab

    def cost_usd(self) -> float:
        return (self.tok_in * PRICE["in"] + self.tok_out * PRICE["out"]) / 1e6
