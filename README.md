# `ticket-triage-qlora` — Fine-Tuning `Qwen2.5-1.5B-Instruct` with QLoRA, MLflow & Rigorous A/B Testing

Adapts an open-weights model (**`Qwen/Qwen2.5-1.5B-Instruct`**, Apache-2.0, ungated) to convert messy customer support / bug tickets into **strict, validated JSON**, tracked with **MLflow**, gated by **GitHub Actions CI**, and benchmarked honestly against prompting across **clean**, **ambiguous**, **adversarial**, and **out-of-distribution (OOD)** test slices.

---

## Why This Project Exists

Most fine-tuning demos stop at *"loss went down."* This repo answers the engineering question:
> **Where does a 4-bit QLoRA fine-tuned 1.5B model actually beat a well-engineered few-shot prompt — and where does it not?**

| Arm | Model | Prompt | Role |
| :--- | :--- | :--- | :--- |
| **A0** | Base `Qwen2.5-1.5B-Instruct` | Short 0-shot schema prompt | Lower bound |
| **A1** | Base `Qwen2.5-1.5B-Instruct` | Engineered rules + 3-shot examples | Fair prompting baseline |
| **B** | QLoRA fine-tuned `Qwen2.5-1.5B-Instruct` | Short 0-shot prompt (same as A0) | Fine-tuned challenger |

All arms are evaluated on the same frozen test set (`n = 150`) with deterministic decoding (`do_sample=False`), **McNemar's exact test**, and **paired bootstrap 95% confidence intervals**.

---

## Architecture & MLOps Stack

- **Base model:** `Qwen/Qwen2.5-1.5B-Instruct` (ungated Apache-2.0, strong JSON baseline, fits Colab Free T4 easily)
- **Quantization:** 4-bit **NF4** double-quantization (`bitsandbytes`) with `float16` compute dtype (tuned for Tesla T4 SM 7.5, which lacks native `bf16` Tensor Cores)
- **Adapter:** LoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on all linear projections (`q/k/v/o/gate/up/down_proj`) + `paged_adamw_8bit`
- **Monitoring & Experiment Tracking:**
  - **MLflow** (`src/tracking.py`) logs params, metrics, Git SHA, GPU type, and JSON artifacts
  - Automatic local fallback to `runs/run_registry.csv` + `runs/<arm>/mlflow_mirror.json`
- **Data Quality & Versioning:**
  - 1,500 examples (`1,200 train / 150 val / 150 test`) with SHA-256 checksums in [`data/manifest.json`](data/manifest.json)
  - Automated schema validation, exact/near-duplicate check, and cross-split leakage check (`src/data_checks.py`)
  - *Transparency note:* The included dataset is a deterministic **synthetic seed** (`src/generate_dataset.py`) with 0 exact cross-split leaks and 60 flagged template near-dups (`jaccard >= 0.90`). Replace or augment with anonymized real tickets and re-run `python -m src.data_checks` before publishing final benchmark claims.
- **CI/CD:** GitHub Actions (`.github/workflows/ci.yml`) verifies dataset integrity and runs all CPU unit tests on every push and PR to `main`.

---

## Repository Layout

```text
ticket-triage-qlora/
├── .github/workflows/ci.yml          # Automated data integrity & unit-test CI
├── configs/
│   ├── base_prompt.yaml              # A0 (0-shot) & A1 (rules + 3-shot) prompts
│   └── qlora_qwen25_1.5b.yaml        # Model, quantization, LoRA, training, MLflow config
├── data/
│   ├── manifest.json                 # SHA-256 checksums, slice stats, integrity report
│   └── processed/                    # train.jsonl (1,200), val.jsonl (150), test.jsonl (150)
├── notebooks/
│   └── train_and_eval_colab.ipynb    # Self-contained Colab T4 GPU pipeline
├── src/
│   ├── schema.py                     # Strict JSON extraction & schema validator
│   ├── prompts.py                    # Shared prompt builders for A0, A1, B
│   ├── data_checks.py                # Dedup, leakage, and manifest generator
│   ├── generate_dataset.py           # Reproducible 1,500-example seed generator
│   ├── metrics.py                    # F1, per-slice stats, McNemar test, bootstrap CI
│   ├── tracking.py                   # MLflow wrapper + CSV/JSON registry fallback
│   └── compare_runs.py               # Auto-generates reports/ab_report.md
├── tests/
│   └── test_pipeline.py              # CPU unit test suite (stdlib unittest / pytest)
├── requirements-local.txt            # Optional lightweight local tooling (mlflow, pytest)
└── requirements-colab.txt            # GPU training stack for Google Colab T4
```

---

## Quickstart

### 1. Local CPU Verification (no GPU / no PyTorch needed)
```bash
python -m src.data_checks
python -m unittest discover -s tests -v
```

### 2. Run QLoRA Fine-Tuning & A/B Eval on Google Colab (Free T4)
1. Push this repo to GitHub as **`ticket-triage-qlora`**.
2. Open [`notebooks/train_and_eval_colab.ipynb`](notebooks/train_and_eval_colab.ipynb) in Google Colab.
3. Select **Runtime → Change runtime type → T4 GPU**.
4. Set `REPO_URL` to your GitHub URL (and leave `USE_GDRIVE = True` so `mlruns/` and the ~50 MB LoRA adapter persist across disconnects).
5. Run all cells top to bottom. Estimated time on T4: **~10–15 minutes**.
6. Download or commit `runs/` and `reports/ab_report.md` back to GitHub.

### 3. View MLflow Dashboard Locally (optional)
```bash
pip install -r requirements-local.txt
mlflow ui --backend-store-uri file:./mlruns
```
Open `http://127.0.0.1:5000` to compare **A0**, **A1**, and **B** side-by-side.

### 4. What You Need to Connect (Minimal!)
- **GitHub:** create repo `ticket-triage-qlora` and push `main`
- **Google Drive (optional, recommended):** persists `mlruns/` and trained adapters across Colab session timeouts
- **Hugging Face token (optional):** **NOT** required to download `Qwen2.5-1.5B-Instruct` — only needed if you set `PUSH_TO_HF = True` to publish your ~50 MB LoRA adapter
- **No paid APIs required.**

---

## Results Summary (Colab T4, `n = 150` Frozen Test Set)

**Trained LoRA Adapter:** [`Harisanth/qwen25-1.5b-ticket-triage-lora`](https://huggingface.co/Harisanth/qwen25-1.5b-ticket-triage-lora) (`73.9 MB` safetensors, `18,464,768` trainable params = `1.18%` of `1.56B`). Full report: [`reports/ab_report.md`](reports/ab_report.md).

| Metric | A0 (0-shot Base) | A1 (Rules + 3-shot Base) | B (QLoRA Fine-Tuned) |
| :--- | :---: | :---: | :---: |
| Schema Valid Rate | 90.0% | 88.7% | **100.0%** |
| Exact Match Rate | 0.0% | 1.3% | **80.0%** |
| Category Macro F1 | 32.0% | 32.6% | **85.9%** |
| Severity Macro F1 | 21.1% | 29.2% | **91.6%** |
| Escalation Macro F1 | 23.6% | 43.2% | **98.0%** |
| Entity Extraction F1 | 6.9% | 14.7% | **94.5%** |
| Missing Info F1 | 1.3% | 6.9% | **96.7%** |
| Avg Prompt Tokens | 140.8 | 553.8 | **140.8** (−74.6% vs A1) |
| Median Latency (ms) | 4946.3 ms | **4718.3 ms** | 6852.1 ms |

- **Statistical significance (B vs. A1):** `+0.7867` exact match (95% bootstrap CI: `[+0.7200, +0.8533]`, McNemar exact: `B only = 118, A1 only = 0, p = 0.0`).
- **Where fine-tuning did NOT win:**
  - **`ood` slice (`n = 30`):** Exact match remained **0.0%** for A0, A1, and B (B raised severity accuracy from `36.7%` to `60.0%`, but still failed full extraction on unseen entities/terminology).
  - **Latency:** Unmerged 4-bit PEFT adapter inference was slower (`6852.1 ms` vs `4718.3 ms` for A1) — merging weights or exporting to GGUF/vLLM resolves this overhead.
- **Seed-data caveat:** `100.0%` exact match on `clean`/`ambiguous`/`adversarial` is on a deterministic synthetic seed (`0` exact leaks, `60` template near-dups flagged in `data/manifest.json`). Replacing with real anonymized tickets is the recommended `v2` step.

---

## License

Code: MIT. Base model (`Qwen/Qwen2.5-1.5B-Instruct`): Apache-2.0.
