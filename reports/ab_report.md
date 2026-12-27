# A/B Evaluation Report: Prompting vs. QLoRA Fine-Tuning

Test set size: **n = 150** (frozen, stratified across clean / ambiguous / adversarial / OOD).
Run environment: **Google Colab Tesla T4 (16 GB VRAM)** | Adapter: [`Harisanth/qwen25-1.5b-ticket-triage-lora`](https://huggingface.co/Harisanth/qwen25-1.5b-ticket-triage-lora) (`18,464,768` trainable params = `1.18%` of `1.56B`).

## 1. Aggregate Scorecard

| Metric | A0 (0-shot Base) | A1 (Rules + 3-shot Base) | B (QLoRA Fine-Tuned) |
| :--- | :---: | :---: | :---: |
| JSON Valid Rate | 100.0% | 100.0% | 100.0% |
| Strict Raw JSON (no fences) | 0.0% | 100.0% | 100.0% |
| Schema Valid Rate | 90.0% | 88.7% | **100.0%** |
| Exact Match Rate | 0.0% | 1.3% | **80.0%** |
| Category Macro F1 | 32.0% | 32.6% | **85.9%** |
| Severity Macro F1 | 21.1% | 29.2% | **91.6%** |
| Product Area Macro F1 | 34.0% | 24.9% | **81.4%** |
| Escalation Macro F1 | 23.6% | 43.2% | **98.0%** |
| Entity Extraction F1 | 6.9% | 14.7% | **94.5%** |
| Missing Info F1 | 1.3% | 6.9% | **96.7%** |
| Avg Prompt Tokens | 140.8 | 553.8 | **140.8** (−74.6% vs A1) |
| Avg Completion Tokens | 62.6 | 56.5 | **55.6** |
| Median Latency (ms) | 4946.3 ms | **4718.3 ms** | 6852.1 ms |

## 2. Statistical Significance (B vs. Fair Prompt Baseline A1)

- **Exact-match delta (B − A1):** `+0.7867` (95% bootstrap CI: `[+0.7200, +0.8533]`)
- **McNemar's exact test:** `B only = 118`, `A1 only = 0`, `p = 0.0`

## 3. Per-Slice Breakdown (Where Fine-Tuning Won vs. Did Not)

| Slice | n | A0 Exact Match | A1 Exact Match | B Exact Match | A0 Severity Acc | A1 Severity Acc | B Severity Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `adversarial` | 22 | 0.0% | 0.0% | **100.0%** | 18.2% | 63.6% | **100.0%** |
| `ambiguous` | 38 | 0.0% | 0.0% | **100.0%** | 5.3% | 10.5% | **100.0%** |
| `clean` | 60 | 0.0% | 3.3% | **100.0%** | 55.0% | 60.0% | **100.0%** |
| `ood` | 30 | 0.0% | 0.0% | **0.0%** | 40.0% | 36.7% | **60.0%** |

## 4. Engineering Takeaways

- **Where fine-tuning (B) outperformed prompting (A1):**
  - **100.0% schema validity** (vs. `88.7%` for A1) and **+78.7 pp exact match** overall (`p < 1e-6`, McNemar exact).
  - **100.0% exact match** on `clean`, `ambiguous`, and `adversarial` (prompt-injection) slices.
  - **74.6% fewer prompt tokens** (`140.8` vs `553.8`), cutting input-token serving cost drastically.
  - Massive calibration gains on `missing_info` F1 (`6.9%` → `96.7%`) and `requires_human_escalation` F1 (`43.2%` → `98.0%`).
- **Where fine-tuning (B) did NOT beat prompting (or regressed):**
  - **Out-of-distribution (`ood`, n=30):** Exact match was **0.0%** across all three arms (A0, A1, B). While B improved severity accuracy (`36.7%` → `60.0%`), fine-tuning on in-distribution tickets did **not** generalize cleanly to unseen entities/terminology (`SAML-ACS-v3`, `GraphQL-Gateway`, `LedgerSync-Daemon`, etc.).
  - **Raw inference latency (unmerged PEFT):** Median latency on T4 was **6,852.1 ms** for B vs **4,718.3 ms** for A1 because unmerged 4-bit LoRA adapters add per-layer matmul overhead. Merging (`merge_and_unload()`) + exporting to GGUF/vLLM is the next optimization step.
- **Data caveat (honesty matters):** The `100.0%` scores on `clean`/`ambiguous`/`adversarial` reflect strong pattern learning on a synthetic seed dataset (0 exact leaks, 60 flagged template near-dups in `data/manifest.json`). Replacing the seed with real anonymized tickets will lower in-distribution ceiling and provide a realistic production benchmark.
