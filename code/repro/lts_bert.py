"""Faithful re-implementation of LTS (Barbosa et al., SIGMOD 2025) following the released code
(github.com/VIDA-NYU/LTS: main_cluster.py, thompson_sampling.py, fine_tune.py).

Kept from the paper / code
  * topic clustering run once before the loop (LDA, dominant topic per row); 5 topics for the
    shark task, 10 otherwise (README commands)
  * Thompson sampling, Beta(0.5 + wins, 0.5 + losses), ONE cluster per iteration, decay 0.99
    applied to every arm after each update
  * reward = 1 iff the newly fine-tuned model's weighted F1 on the expert validation set beats
    the baseline (0.5 at start, then the last accepted model's score); otherwise the model reverts
  * iteration 0: rows sampled at random inside the drawn cluster; later iterations: the current
    model predicts the cluster, up to sample_size/2 predicted positives + predicted negatives,
    random inside each group; a drawn cluster with no predicted positives is redrawn
  * 10 iterations x sample_size (200 -> 2,000 labels; 50 -> 500 labels for the 500 budget)
  * classifier: bert-base-uncased (BertForSequenceClassification), fine-tuning CONTINUES from the
    last accepted checkpoint on the current batch (+ positives carried over from rejected
    iterations); lr 2e-5, batch 32, <= 20 epochs, early stopping patience 5 on eval loss, best
    epoch by eval accuracy, weighted CE [0.2, 0.8] when neg/pos >= 2, max_length 512
Deviations (documented in the report)
  * LDA: sklearn LatentDirichletAllocation (nhs._lda, word counts) instead of gensim, seeded
  * dynamic padding + fp16 autocast (same model, faster than padding to 512)
  * weight_decay 0 (Trainer default, as in the code); dropout default 0.1 (the code's 0.2 override
    is applied after the layers are built and has no effect)
  * the expert validation set: 500 random pool rows with reference labels, free of charge (the
    paper's ~500 expert ads); the rows are removed from every method's pool
"""
from __future__ import annotations

import copy
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

# local copy on the HPC (set by hpc/config.env); the hub name elsewhere
CKPT = os.environ.get("BERT_CKPT", "bert-base-uncased")
DEV = "cuda" if torch.cuda.is_available() else "cpu"

_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(CKPT)
    return _tok


def new_model(seed: int):
    from transformers import AutoModelForSequenceClassification
    torch.manual_seed(seed)
    m = AutoModelForSequenceClassification.from_pretrained(CKPT, num_labels=2)
    return m.to(DEV)


import os
# tokens per batch: 16384 keeps activations inside an 8 GB RTX 4060; the A100 jobs set 65536.
MAX_TOKENS_PER_BATCH = int(os.environ.get("LTS_MAX_TOKENS", "16384"))
TRAIN_MICRO_TOKENS = int(os.environ.get("LTS_TRAIN_MICRO_TOKENS", "8192"))


def _encode(texts):
    tok = tokenizer()
    return tok(list(texts), truncation=True, max_length=512, padding=False)["input_ids"]


def _collate(ids_list):
    L = max(len(x) for x in ids_list)
    ids = torch.zeros((len(ids_list), L), dtype=torch.long)
    att = torch.zeros((len(ids_list), L), dtype=torch.long)
    for j, x in enumerate(ids_list):
        ids[j, :len(x)] = torch.as_tensor(x)
        att[j, :len(x)] = 1
    return {"input_ids": ids.to(DEV), "attention_mask": att.to(DEV)}


def _token_batches(ids, order, max_rows, max_tokens=MAX_TOKENS_PER_BATCH):
    """Split ``order`` into consecutive batches with rows * longest_row <= max_tokens."""
    cur, L = [], 0
    for i in order:
        n = len(ids[i])
        if cur and (len(cur) + 1 > max_rows or (len(cur) + 1) * max(L, n) > max_tokens):
            yield np.asarray(cur)
            cur, L = [], 0
        cur.append(i)
        L = max(L, n)
    if cur:
        yield np.asarray(cur)


@torch.no_grad()
def predict_proba(model, texts, ids=None) -> np.ndarray:
    """P(positive) for every text; rows sorted by length, batches capped by token count."""
    model.eval()
    ids = _encode(texts) if ids is None else ids
    out = np.zeros(len(ids), dtype=np.float32)
    order = np.argsort([len(x) for x in ids], kind="stable")
    for b in _token_batches(ids, order, max_rows=512):
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            logits = model(**_collate([ids[i] for i in b])).logits.float()
        out[b] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    return out


def weighted_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="weighted", zero_division=0))


def fine_tune(model, tr_texts, tr_y, va_texts, va_y, seed, epochs=20, patience=5, lr=2e-5, bs=32):
    """Continue fine-tuning ``model`` (HF Trainer settings of fine_tune.py). Returns best model."""
    tr_y = np.asarray(tr_y)
    n_pos, n_neg = int(tr_y.sum()), int((tr_y == 0).sum())
    w = torch.tensor([0.2, 0.8], device=DEV) if (n_pos == 0 or n_neg / max(n_pos, 1) >= 2) else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    steps = epochs * int(np.ceil(len(tr_texts) / bs))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / max(steps, 1)))  # HF linear decay
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    rng = np.random.default_rng(seed)
    best_acc, best_state, best_loss, bad = -1.0, None, np.inf, 0
    va_y = np.asarray(va_y)
    tr_ids, va_ids = _encode(tr_texts), _encode(va_texts)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr_texts))
        for s in range(0, len(order), bs):  # one optimizer step per 32 rows (gradient accumulation)
            b = order[s:s + bs]
            opt.zero_grad(set_to_none=True)
            sub = sorted(b, key=lambda i: len(tr_ids[i]))
            for mb in _token_batches(tr_ids, sub, max_rows=bs, max_tokens=TRAIN_MICRO_TOKENS):
                yb = torch.as_tensor(tr_y[mb], device=DEV)
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    logits = model(**_collate([tr_ids[i] for i in mb])).logits.float()
                # mean loss over the full 32-row batch (weighted CE normalises by the summed weights)
                if w is None:
                    loss = F.cross_entropy(logits, yb, reduction="sum") / len(b)
                else:
                    loss = F.cross_entropy(logits, yb, weight=w, reduction="sum") / float(w[torch.as_tensor(tr_y[b], device=DEV)].sum())
                scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        # epoch evaluation on the expert validation set (eval_strategy="epoch")
        pv = predict_proba(model, va_texts, va_ids)
        eval_loss = float(F.cross_entropy(torch.log(torch.tensor(np.stack([1 - pv, pv], 1)).clamp_min(1e-7)),
                                          torch.as_tensor(va_y), weight=None if w is None else w.cpu()))
        acc = float(((pv >= 0.5).astype(int) == va_y).mean())
        if acc > best_acc:  # load_best_model_at_end, metric_for_best_model = eval_accuracy
            best_acc, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if eval_loss < best_loss - 1e-12:  # EarlyStoppingCallback(patience=5) on eval_loss
            best_loss, bad = eval_loss, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model


def run_lts(ctx, labeler, budget: int, seed: int, val_idx, val_y, n_topics: int, iters: int = 10,
            log=print):
    """Returns (labeled rows, labels, final model, timing dict, per-iteration log)."""
    t_all = time.perf_counter()
    rng = np.random.default_rng([seed, 31337])
    sample_size = budget // iters
    t0 = time.perf_counter()
    topics = ctx.clusters("lda", n_topics)
    t_cluster = time.perf_counter() - t0
    K = int(topics.max()) + 1
    wins, losses = np.zeros(K), np.zeros(K)
    a0 = b0 = 0.5
    decay = 0.99
    baseline = 0.5
    texts = ctx.texts
    va_texts = [texts[i] for i in val_idx]
    t0 = time.perf_counter()
    all_ids = _encode(texts)  # tokenize the table once; counted as loop inference time
    t_tok = time.perf_counter() - t0
    base = new_model(seed)
    base_state = None  # None = pre-trained BERT with a fresh head (no accepted model yet)
    accepted = False
    avail = ctx.pool_mask.copy()
    L, Y = [], []
    carried_pos: list[int] = []
    t_inf = t_train = t_lab = 0.0
    hist = []
    for it in range(iters):
        tried = set()
        pick = None
        last = None
        while True:
            theta = rng.beta(a0 + wins, b0 + losses)
            for c in tried:
                theta[c] = -1
            for c in range(K):
                if not avail[topics == c].any():
                    theta[c] = -1
            c = int(np.argmax(theta))
            if theta[c] < 0:  # nothing left that qualifies: fall back to the last draw
                c = last
                break
            last = c
            rows = np.flatnonzero(avail & (topics == c))
            if it == 0:
                pick = rng.choice(rows, size=min(sample_size, len(rows)), replace=False)
                break
            t1 = time.perf_counter()
            pr = predict_proba(base, None, [all_ids[i] for i in rows])
            t_inf += time.perf_counter() - t1
            pos, neg = rows[pr >= 0.5], rows[pr < 0.5]
            if len(pos) == 0:  # code: cluster without predicted positives -> redraw, no update
                tried.add(c)
                continue
            n_p = min(len(pos), sample_size // 2)
            n_n = min(len(neg), sample_size - n_p)
            pick = np.concatenate([rng.choice(pos, n_p, replace=False), rng.choice(neg, n_n, replace=False)])
            break
        if pick is None:  # every cluster redrawn without predicted positives: random rows of cluster c
            rows = np.flatnonzero(avail & (topics == c))
            pick = rng.choice(rows, size=min(sample_size, len(rows)), replace=False)
        if len(pick) < sample_size:  # cluster exhausted: top up at random so the budget is spent
            rest = np.flatnonzero(avail & ~np.isin(np.arange(len(avail)), pick))
            pick = np.concatenate([pick, rng.choice(rest, sample_size - len(pick), replace=False)])
        pick = rng.permutation(pick).astype(np.int64)
        t1 = time.perf_counter()
        y = labeler.label(pick)
        t_lab += time.perf_counter() - t1
        avail[pick] = False
        L += pick.tolist()
        Y += y.tolist()
        # train on this batch + positives carried over from rejected iterations
        tr = list(pick) + carried_pos
        tr_y = list(y) + [1] * len(carried_pos)
        prev_state = copy.deepcopy(base.state_dict()) if accepted else None
        t1 = time.perf_counter()
        base = fine_tune(base, [texts[i] for i in tr], tr_y, va_texts, val_y, seed * 100 + it)
        pv = predict_proba(base, None, [all_ids[i] for i in val_idx])
        t_train += time.perf_counter() - t1
        f1w = weighted_f1(val_y, (pv >= 0.5).astype(int))
        r = 1.0 if f1w > baseline else 0.0
        if r:
            baseline = f1w
            accepted = True
            carried_pos = []
        else:
            carried_pos += [int(i) for i, v in zip(pick, y) if v == 1]
            if prev_state is not None:
                base.load_state_dict(prev_state)
            else:
                base = new_model(seed)
        wins[c] += r
        losses[c] += 1 - r
        wins *= decay
        losses *= decay
        hist.append({"iter": it, "cluster": c, "pos": int(np.sum(y)), "val_wf1": f1w, "reward": r})
        log(f"  it{it} cluster {c} pos {int(np.sum(y))}/{len(y)} val wF1 {f1w:.3f} reward {r:.0f}")
    timing = {"t_cluster": t_cluster, "t_loop_infer": t_inf + t_tok, "t_loop_train": t_train,
              "t_label_wait": t_lab, "t_total": time.perf_counter() - t_all}
    return np.asarray(L), np.asarray(Y), base, timing, hist
