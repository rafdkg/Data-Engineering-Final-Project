# Code

This folder is the exact code that produced every number in the paper. Its layout is the project
directory used on NYU Burst (`p6/`), so the scripts run from here unchanged.

| Path | What it is |
| --- | --- |
| `Data-Engineering-Final-Project-core/` | The QSB library `nhs` (samplers, LR proxy, data preparation, embeddings) at commit 21eaf82, plus one fix: the k-means cache is written atomically so parallel jobs cannot read a half-written file |
| `repro/run_repro.py` | The experiment runner: every method, both label sources, all metrics and timings, one CSV row per run |
| `repro/lts_bert.py` | LTS, faithful to its released code (LDA topics, Thompson sampling, BERT fine-tuned each iteration, F1 reward) |
| `repro/anchoral.py` | AnchorAL (query start and the paper's oracle start) |
| `repro/extra_baselines.py` | QSB seeded by LLM-written synthetic positives (`qsb_synth`); SEALS and keyword rules come from `nhs` |
| `repro/qsb_auto.py` | QSB-Auto: QSB plus a prevalence switch |
| `repro/qsb_switch.py`, `repro/switch/` | **QSB-Switch, the final method**, and the seed-0 selection of its F1 rule (`rule_choice.json`) |
| `repro/qsb_pool.py`, `repro/qsb_anchor.py` | Variants that were tested and rejected (reported in the paper) |
| `repro/label_vllm.py`, `repro/gen_llm_assets.py`, `repro/prompts/` | Qwen2.5-14B labels for every row, and Qwen's keywords and synthetic positives |
| `repro/restore_llm_assets.py` | Rebuilds Qwen's keywords and synthetic positives from `results/llm_assets/` without a GPU |
| `repro/gemini.py`, `repro/gemini_calib.py` | Gemini calibration of the prompts (reads the key from the file named by `GEMINI_KEY_FILE`; no key is stored here) |
| `repro/summarize_hpc.py` | Tables and paired sign tests from the per-run CSVs |
| `repro/sweep/plot_sweep.py` | Design-value sweep curves (clusters, seed share, random share, seed cap) |
| `repro/results/` | Development runs on 20 Newsgroups used to fix settings before testing |
| `hpc/` | Slurm jobs and their READMEs (`README_HPC.md` first) |
| `tri/bench.py` | Shared metrics (kinds coverage) |

Method names for `--methods`: `chung`, `lts_bert`, `anchoral_lr_query`, `anchoral_lr_oracle`, `seals`,
`keyword_llm`, `qsb`, `qsb_bert`, `qsb_auto`, `qsb_auto_hy`, `qsb_synth`, `qsb_anchor`, `qsb_pool`,
`qsb_switch`.

## 1. Data

Run inside `Data-Engineering-Final-Project-core/` (Python 3.11, `pip install -r requirements.txt`
after installing PyTorch):

```bash
# Toxic Conversations downloads automatically. Jigsaw: put Kaggle's train.csv (Jigsaw Toxic Comment
# Classification Challenge) in data/raw/jigsaw/. Shark: put shark_trophy.csv and validation_sharks.csv
# from github.com/VIDA-NYU/LTS (data_use_cases/) in data/raw/lts/.
python -m nhs.data.prepare --task toxic_conv jigsaw lts_shark
python -m nhs.embed --task toxic_conv jigsaw_threat jigsaw_severe lts_shark
```

Then, from `code/`, rebuild the keywords and example positives Qwen wrote for each task (saved in
`results/llm_assets/qwen2.5-14b.json`; no GPU or LLM needed). `keyword_llm`, `qsb_synth` and
`qsb_switch` read them:

```bash
python repro/restore_llm_assets.py
```

## 2. Quick check: reproduce published numbers in about 3 minutes on a laptop

Needs only the Shark data (`--task lts_shark` in step 1). From `code/`:

```bash
python repro/run_repro.py --labeler reference --seeds 0 --budgets 500 2000 --tasks lts_shark     --pos-rates natural --methods chung qsb seals qsb_synth --tag check
```

`repro/results/check/lts_shark__nat__s0.csv` should match the published runs exactly
(`results/gold/` and `results/gold_extra/`, same file name):

| Method | Budget | True positives per call | Kinds | F1 |
| --- | --- | --- | --- | --- |
| chung | 500 | 0.0480 | 0.70 | 0.733 |
| qsb | 500 | 0.6840 | 0.65 | 0.658 |
| seals | 500 | 0.7280 | 0.70 | 0.732 |
| qsb_synth | 500 | 0.6760 | 0.75 | 0.679 |
| chung | 2000 | 0.0455 | 0.95 | 0.737 |
| qsb | 2000 | 0.2940 | 0.90 | 0.796 |
| seals | 2000 | 0.3195 | 1.00 | 0.811 |
| qsb_synth | 2000 | 0.2925 | 0.95 | 0.800 |

We checked this from a fresh clone on a Windows laptop (CPU only): all eight rows were identical.

## 3. All gold-label runs of the LR-only methods (CPU)

From `code/`, after step 1 for all four tasks:

```bash
python repro/run_repro.py --labeler reference --seeds 0 1 2 3 4 --budgets 500 2000     --methods chung qsb seals anchoral_lr_query anchoral_lr_oracle qsb_synth keyword_llm --tag gold
```

Results go to `repro/results/<tag>/`, one CSV per task, positive rate and seed.
`lts_bert`, `qsb_bert`, `qsb_auto_hy` and `qsb_switch` fine-tune BERT and need a GPU. Runs with Qwen
labels (`--labeler llm`) need Qwen's answer for every row, which `repro/label_vllm.py` produces on an
A100 (about 1.3 GPU-hours for all four tables); they are not stored in this repository.

## 4. Everything, as run for the paper (NYU Burst)

Copy `code/` to Burst as `/scratch/$USER/p6_llm/p6`, then follow `hpc/README_HPC.md`:
`bash hpc/run_all.sh <SLURM_ACCOUNT>` installs the environment (vLLM 0.8.5, transformers 4.51.3,
torch 2.6), downloads Qwen2.5-14B-Instruct and bert-base-uncased, labels every row with Qwen, and runs
all methods with gold and Qwen labels. The other `hpc/run_*.sh` scripts add the extra baselines, the
budget curve (1,000 and 5,000 labels), QSB-Switch and the design-value sweep. All jobs ask for at most
7 hours. Measured compute: about 60 A100-hours plus 4.6 CPU-hours for the sweep.

## 5. Tables and figures from the provided results

```bash
python repro/summarize_hpc.py            # reads repro/results/; copy ../results/* there first
python repro/sweep/plot_sweep.py ../results
```
