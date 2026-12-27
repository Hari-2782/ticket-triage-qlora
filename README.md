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

## Results Summary

> _Pending first Colab T4 run — `notebooks/train_and_eval_colab.ipynb` auto-generates `reports/ab_report.md` and populates `runs/run_registry.csv`._

---

## License

Code: MIT. Base model (`Qwen/Qwen2.5-1.5B-Instruct`): Apache-2.0.
