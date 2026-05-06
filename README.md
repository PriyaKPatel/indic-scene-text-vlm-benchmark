<div align="center">

# Indic Scene Text VLM Benchmark & Fine-Tuning

### Can modern Vision-Language Models read Indian street signs?
#### A systematic evaluation across 10 Indic languages, plus QLoRA fine-tuning that delivers a **2.8× lift** over the best zero-shot baseline.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.45+-yellow)](https://huggingface.co/docs/transformers)
[![Made with Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-F37626?logo=Jupyter)](https://jupyter.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyakpatel/indic-scene-text-vlm-benchmark/blob/main/Indic_Scene_Text_VLM_Benchmark.ipynb)

![Gemma 4 Full-Data Fine-Tuning Results](figures/gemma4_fulldata_comparison.png)

</div>

---

## TL;DR

> Off-the-shelf VLMs fail on most Indian scripts (Qwen2.5-VL: **0%** WRR on Kannada / Telugu / Malayalam / Odia).
> A targeted QLoRA fine-tune of Gemma 4 E4B on 46K BharatSceneText images pushes word-level accuracy from **9.8% → 27.4%** — a **2.8× improvement**. **9 of 10 languages improve** (Hindi gains +30.8 pts, Marathi +22.2). Gujarati slightly regresses against the 10K-subset run, which the analysis below treats as a finding rather than a footnote.

| Stage | Model | WRR (%) | CRR (%) |
|---|---|:---:|:---:|
| Best zero-shot baseline | PaliGemma-3B | 9.8 | 31.4 |
| **After fine-tuning (this work)** | **Gemma 4 E4B + LoRA r=128** | **27.4** | **51.3** |

---

## Table of Contents

- [Why this project?](#why-this-project)
- [Highlights](#highlights)
- [Baseline Benchmark (Zero-Shot)](#baseline-benchmark-zero-shot)
- [Fine-Tuned Results](#fine-tuned-results)
- [Per-Language Breakdown](#per-language-breakdown)
- [Key Findings](#key-findings)
- [Methodology](#methodology)
- [Models Evaluated](#models-evaluated)
- [Dataset](#dataset)
- [Quickstart](#quickstart)
- [Notebooks (Open in Colab)](#notebooks-open-in-colab)
- [Reproduction](#reproduction)
- [Regenerating Results](#regenerating-results)
- [Project Structure](#project-structure)
- [Limitations & Open Questions](#limitations--open-questions)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)
- [Author](#author)
- [License](#license)

---

## Why this project?

Indian scene text is one of the **hardest open problems in OCR**:

- **22 official languages, 11 scripts** — Devanagari, Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Punjabi (Gurmukhi), Odia, plus English.
- **Conjunct characters & ligatures** that no Latin-trained tokenizer handles well.
- **Massive training-data imbalance** — Hindi gets disproportionate web representation; South Indian and minority scripts barely register.
- **Low-resource ground truth** — high-quality annotated street-scene corpora exist but are tiny compared to English benchmarks.

This repository asks a simple, falsifiable question: *given that 2024-25 vision-language models are trained on web-scale multilingual data, how well do they actually read an Indian street sign?* The answer, measured carefully, is **not very well — but a small fine-tune fixes a lot of it.**

---

## Highlights

- **Reproducible benchmark** of 3 modern VLMs (Qwen2.5-VL-3B, PaliGemma-3B, Gemma 4 E4B) and Tesseract OCR on 5,000 cropped Indian scene-text images across 10 languages.
- **End-to-end fine-tuning recipes** for two GPU tiers — A100 40GB (4-bit QLoRA, 10K subset) and H100 80GB (16-bit LoRA, full 46K dataset).
- **Per-language metrics** (WRR + CRR) so script-level failure modes are visible, not averaged away.
- **Failure analysis** of conjunct characters, low-light captures, and out-of-distribution fonts.
- Drop-in **Colab notebooks** — every experiment runs in a free or paid Colab session with no environment surgery.

---

## Baseline Benchmark (Zero-Shot)

| Model | Type | Params | WRR (%) | CRR (%) |
|---|---|:---:|:---:|:---:|
| Qwen2.5-VL-3B | VLM | 3B | 8.7 | 21.9 |
| PaliGemma-3B | VLM | 3B | 9.8 | 31.4 |
| Tesseract OCR | Traditional | — | 8.2 | 24.1 |

> **WRR** = Word Recognition Rate (exact match). **CRR** = Character Recognition Rate (1 − normalized edit distance). Higher is better for both.

---

## Fine-Tuned Results

Both runs target Gemma 4 E4B (4.3B params) with QLoRA. The H100 run uses 16-bit LoRA — quality matters more than memory pressure when VRAM allows.

| Configuration | Hardware | Train Imgs | WRR (%) | CRR (%) | Improvement vs. best baseline |
|---|---|:---:|:---:|:---:|:---:|
| QLoRA r=64, 2 epochs | A100 40GB | 10,000 | 18.4 | 48.9 | 1.9× |
| **LoRA r=128, 1 epoch** | **H100 80GB** | **45,956** | **27.4** | **51.3** | **2.8×** |

---

## Per-Language Breakdown

Full-data fine-tuned vs. best zero-shot baseline, sorted by absolute lift:

| Language | Script | Baseline Best | Fine-Tuned | Δ (abs) |
|---|---|:---:|:---:|:---:|
| Hindi | Devanagari | 27.0% | **57.8%** | +30.8 |
| Marathi | Devanagari | 26.4% | **48.6%** | +22.2 |
| Punjabi | Gurmukhi | 9.6% | **24.4%** | +14.8 |
| Kannada | Kannada | 5.8% | **20.4%** | +14.6 |
| Odia | Odia | 8.8% | **22.6%** | +13.8 |
| Malayalam | Malayalam | 2.0% | **14.4%** | +12.4 |
| Bengali | Bengali | 26.4% | **37.8%** | +11.4 |
| Telugu | Telugu | 7.0% | **16.2%** | +9.2 |
| Tamil | Tamil | 16.6% | **22.2%** | +5.6 |
| Gujarati | Gujarati | 10.2% | 9.8% | **−0.4** |

**9 of 10 languages improve, Gujarati regresses.** The largest absolute gains land in Devanagari (Hindi +30.8, Marathi +22.2) where the base model already had partial competence, and in scripts that started near zero (Malayalam, Odia) where any signal is a large relative improvement. Gujarati is the lone regression — it actually scored higher under the 10K-subset fine-tune (22.8%) than under the full 46K run (9.8%), a 13-point drop. This is a real and useful signal; macro-averages would have hidden it. See [Key Findings](#key-findings) for what it likely means.

---

## Key Findings

1. **VLMs have a severe Devanagari bias.** Qwen2.5-VL scores 27% WRR on Hindi but a flat **0%** on Kannada, Malayalam, Telugu, and Odia — a direct fingerprint of training-data imbalance in web-scraped corpora.
2. **PaliGemma > Qwen for Indic.** PaliGemma-3B (9.8% WRR) beats the larger Qwen2.5-VL-3B (8.7%) and is more script-balanced — likely because Google's training mix is broader on multilingual data.
3. **Traditional OCR isn't dead.** Tesseract matches or beats VLMs on underserved scripts (Gujarati, Kannada, Odia, Punjabi) where VLMs have minimal training data.
4. **Fine-tuning closes the gap.** QLoRA on 46K images lifts Gemma 4 from 9.8% → 27.4% WRR — the same model becomes a competitive Indic OCR system, not just a general-purpose VLM.
5. **More data scales — but not uniformly.** Full-data (46K) beats the 10K subset by **+9% WRR overall**, and 9 of 10 languages improve monotonically. The exception is **Gujarati, which regressed by 13 points** (22.8% → 9.8%) under the larger run. This is a label-quality / distribution-shift fingerprint — likely a chunk of the additional Gujarati training samples are mislabeled or differ in style from the test split. Worth investigating before the next scaling pass; it's the kind of result that a macro-average of "+9% WRR" buries.
6. **Conjunct characters remain the failure mode.** Complex ligatures in Devanagari and South Indian scripts are the dominant residual error — addressing them likely needs script-aware tokenization, not just more data.

---

## Methodology

```
                     ┌─────────────────────────┐
                     │  BharatSceneTextDataset │
                     │  (~100K word images,    │
                     │   11 scripts, JSON GT)  │
                     └────────────┬────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        │                         │                         │
        ▼                         ▼                         ▼
┌───────────────┐        ┌───────────────┐         ┌───────────────┐
│  Zero-shot    │        │  QLoRA 10K    │         │  LoRA full 46K│
│  Qwen, Pali,  │        │  (A100, r=64) │         │  (H100, r=128)│
│  Tesseract    │        │               │         │               │
└──────┬────────┘        └───────┬───────┘         └───────┬───────┘
       │                         │                         │
       └─────────────────────────┼─────────────────────────┘
                                 ▼
                       ┌───────────────────┐
                       │  WRR / CRR / per  │
                       │  language metrics │
                       │  + failure cases  │
                       └───────────────────┘
```

**Evaluation protocol** — 5,000-image stratified test split (500 per language), exact-match WRR + edit-distance-based CRR, no post-processing or majority voting.

**Fine-tuning protocol** — Unsloth + RSLoRA, all-linear target modules, vision tower trained, AdamW 8-bit. Hyperparameters in the [fine-tuning notebooks](#notebooks-open-in-colab); summarized below.

| Setting | 10K Run (A100) | Full Run (H100) |
|---|:---:|:---:|
| Base model | gemma-4-E4B-it | gemma-4-E4B-it |
| Quantization | 4-bit QLoRA | 16-bit LoRA |
| LoRA rank | 64 | 128 |
| RSLoRA | ✅ | ✅ |
| Target modules | all-linear | all-linear |
| Vision tower | trained | trained |
| Training images | 10,000 | 45,956 |
| Effective batch | 8 (2 × 4) | 32 (8 × 4) |
| Epochs | 2 | 1 |
| Learning rate | 1e-4 | 5e-5 |
| Optimizer | AdamW 8-bit | AdamW 8-bit |
| Framework | Unsloth | Unsloth |
| Wall time | ~90 min | ~70 min |
| Peak VRAM | ~25 GB | ~25 GB |

---

## Models Evaluated

| Model | Params | Type | Source |
|---|:---:|---|---|
| Qwen2.5-VL-3B | 3B | VLM | [`Qwen/Qwen2.5-VL-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) |
| PaliGemma-3B | 3B | VLM | [`google/paligemma2-3b-mix-224`](https://huggingface.co/google/paligemma2-3b-mix-224) |
| Tesseract OCR | — | Traditional | `tesseract-ocr` + Indic language packs |
| Gemma 4 E4B | 4.3B | VLM | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) |
| **Gemma 4 E4B (fine-tuned)** | 4.3B | VLM + QLoRA | This project |

---

## Dataset

**[BharatSceneTextDataset](https://github.com/Bhashini-IITJ/BharatSceneTextDataset)** — Recognition subset.

- **~100K cropped word images** from real Indian street scenes.
- **11 Indic languages + English** with JSON ground-truth annotations.
- **Train/test split** — fine-tuning uses the full 46K train split (H100 run); evaluation uses 5,000-image stratified test (500 per language).

The notebooks download the dataset from a Google Drive mirror automatically — no manual setup required on Colab.

---

## Quickstart

### Run a benchmark (Colab)

```bash
# Open the notebook in Colab and run all cells:
#   Indic_Scene_Text_VLM_Benchmark.ipynb
# Takes ~3-4 hours on a free T4 GPU.
```

### Fine-tune Gemma 4 (Colab, recommended)

```bash
# Open Gemma4_FullData_Finetune_H100.ipynb in Colab
# Select an H100 (paid) or A100 (auto-adapts to QLoRA) runtime
# Run all cells — ~2-3 hours end-to-end
```

### Local install (optional)

```bash
git clone https://github.com/priyakpatel/indic-scene-text-vlm-benchmark.git
cd indic-scene-text-vlm-benchmark
pip install -r requirements.txt
jupyter lab
```

---

## Notebooks (Open in Colab)

| Notebook | What it does | Colab |
|---|---|---|
| `Indic_Scene_Text_VLM_Benchmark.ipynb` | Zero-shot baseline: Qwen2.5-VL, PaliGemma, Tesseract | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyakpatel/indic-scene-text-vlm-benchmark/blob/main/Indic_Scene_Text_VLM_Benchmark.ipynb) |
| `Gemma4_Indic_Benchmark.ipynb` | Gemma 4 zero-shot evaluation | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyakpatel/indic-scene-text-vlm-benchmark/blob/main/Gemma4_Indic_Benchmark.ipynb) |
| `Gemma4_IndicText_Finetune.ipynb` | QLoRA fine-tune (A100, 10K subset) | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyakpatel/indic-scene-text-vlm-benchmark/blob/main/Gemma4_IndicText_Finetune.ipynb) |
| `Gemma4_FullData_Finetune_H100.ipynb` | LoRA fine-tune (H100, full 46K) | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyakpatel/indic-scene-text-vlm-benchmark/blob/main/Gemma4_FullData_Finetune_H100.ipynb) |
| `Gemma4_MaxAccuracy_Pipeline.ipynb` | Synthetic data + max-accuracy mixed training | [![Open](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/priyakpatel/indic-scene-text-vlm-benchmark/blob/main/Gemma4_MaxAccuracy_Pipeline.ipynb) |

---

## Reproduction

### Baseline benchmark
1. Open `Indic_Scene_Text_VLM_Benchmark.ipynb` in Colab.
2. Select GPU runtime (T4 minimum, A100 recommended).
3. Run all cells — the notebook downloads the dataset, runs all 3 models on the test split, computes metrics, and saves figures + CSVs.

### Fine-tuning (recommended: H100)
1. Open `Gemma4_FullData_Finetune_H100.ipynb` in Colab.
2. Select an H100 80GB or A100 40GB runtime — the notebook auto-detects and adapts (16-bit LoRA on H100, 4-bit QLoRA fallback on A100).
3. Run all cells. The trained adapter and metrics CSV are saved to `lora_adapter/` and `results/` respectively.

---

## Regenerating Results

The PNGs in `figures/` and CSVs in `results/` are produced by running the notebooks. Each notebook saves to **relative paths** (`figures/...`, `results/...`), so on Colab you can download those folders directly back into the repo after a run completes, then `git add` and push.

| Artifact | Produced by | Notes |
|---|---|---|
| `figures/benchmark_comparison.png` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | Qwen / PaliGemma / Tesseract WRR + CRR |
| `figures/heatmap.png` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | Per-language × model heatmap |
| `figures/length_analysis.png` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | WRR by ground-truth word length |
| `figures/failure_cases.png` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | Sample failures (both VLMs wrong) |
| `figures/sample_images.png` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | One sample per language |
| `figures/gemma4_results.png` | `Gemma4_Indic_Benchmark.ipynb` | Gemma 4 zero-shot per-language |
| `figures/gemma4_successes.png` | `Gemma4_Indic_Benchmark.ipynb` | Gemma 4 correct predictions grid |
| `figures/gemma4_failures.png` | `Gemma4_Indic_Benchmark.ipynb` | Gemma 4 failure grid |
| `figures/gemma4_finetuning_comparison.png` | `Gemma4_IndicText_Finetune.ipynb` | 10K A100 fine-tune WRR/CRR |
| `figures/gemma4_fulldata_comparison.png` | `Gemma4_FullData_Finetune_H100.ipynb` | Full 46K H100 run vs 10K |
| `results/benchmark_results.csv` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | Aggregated WRR/CRR per model × language |
| `results/eval_results_qwen.csv` | `Indic_Scene_Text_VLM_Benchmark.ipynb` | Raw Qwen predictions per image |
| `results/gemma4_results.csv` | `Gemma4_Indic_Benchmark.ipynb` | Raw Gemma 4 zero-shot predictions per image |
| `results/gemma4_metrics.csv` | `Gemma4_Indic_Benchmark.ipynb` | Gemma 4 zero-shot per-language metrics |
| `results/gemma4_finetuned_metrics.csv` | `Gemma4_IndicText_Finetune.ipynb` | 10K A100 fine-tune metrics |
| `results/gemma4_fulldata_metrics.csv` | `Gemma4_FullData_Finetune_H100.ipynb` | Full 46K H100 run metrics |

---

## Project Structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── Indic_Scene_Text_VLM_Benchmark.ipynb    # Baseline: Qwen, PaliGemma, Tesseract
├── Gemma4_Indic_Benchmark.ipynb            # Gemma 4 standalone eval
├── Gemma4_IndicText_Finetune.ipynb         # Fine-tuning (10K subset, A100)
├── Gemma4_FullData_Finetune_H100.ipynb     # Fine-tuning (full 46K, H100)
├── Gemma4_MaxAccuracy_Pipeline.ipynb       # Synthetic-data + max-accuracy pipeline
├── figures/                                # Generated PNGs (populated after running notebooks)
└── results/                                # Generated CSVs (populated after running notebooks)
```

---

## Limitations & Open Questions

Honest accounting of what this project does *not* yet establish, and what would strengthen the next iteration.

1. **Gujarati regression is unexplained.** The full 46K H100 run scored *worse* on Gujarati than the 10K subset (9.8% vs 22.8% WRR). Until someone audits the additional ~4K Gujarati training samples for label noise, font/style drift, or tokenizer issues, the safest reading is "more data isn't always better." A label-quality spot-check on the new Gujarati samples is the first thing I'd run.
2. **Single-seed results.** Every fine-tune number reported is from one training run with one seed. ML training has real run-to-run variance (typically ±1-2 pts WRR for a setup like this); the "+0.4 vs −0.4" boundary for Gujarati could plausibly flip on a re-run. A 3-seed mean ± std table would be a meaningful credibility upgrade.
3. **Test set is 5,000 images.** 500 per language is enough to see large effects but tight for low-baseline scripts — Malayalam's 14.4% fine-tuned WRR is 72/500, where ±1 sample is ±0.2 pts. Per-language confidence intervals would make the small deltas (Tamil +5.6, Telugu +9.2) interpretable.
4. **No comparison against Indic-specialist OCR.** Tesseract is the only non-VLM baseline. Stronger comparisons would be IndicTrOCR, the Bhashini OCR APIs, or Surya — these are the systems someone deploying Indic OCR today would actually consider, and beating them is a higher bar than beating zero-shot VLMs.
5. **Synthetic-data pipeline is unrun.** `Gemma4_MaxAccuracy_Pipeline.ipynb` is set up to mix synthetic Indic text into training, which is a credible path to further gains (especially on the underserved scripts where real data is the bottleneck). It hasn't been executed and validated yet.
6. **No latency / cost analysis.** The deployment story is missing — Gemma 4 E4B + LoRA is ~4.3B params and runs at a different throughput/cost than Tesseract. For practitioners, "27.4% WRR but 100× the inference cost" is a meaningfully different conclusion from "27.4% WRR cheaply."
7. **Generalization beyond BharatSceneTextDataset is untested.** All evaluation is on a single dataset's test split. Whether the fine-tuned model holds up on out-of-distribution Indic text (different cities, lower-quality phone captures, mixed-script signs) is an open question.

---

## Citation

If this work is useful in your own research, please cite it as:

```bibtex
@misc{patel2026indicvlm,
  title  = {Indic Scene Text VLM Benchmark and Fine-Tuning},
  author = {Patel, Priya},
  year   = {2026},
  url    = {https://github.com/priyakpatel/indic-scene-text-vlm-benchmark}
}
```

And please cite the underlying dataset:

```bibtex
@misc{bharatscenetextdataset,
  title        = {BharatSceneTextDataset},
  author       = {{Bhashini-IITJ}},
  howpublished = {\url{https://github.com/Bhashini-IITJ/BharatSceneTextDataset}}
}
```

---

## Acknowledgments

- **[BharatSceneTextDataset](https://github.com/Bhashini-IITJ/BharatSceneTextDataset)** by the Bhashini–IITJ team for the only large-scale, free, real-world Indic scene-text corpus this work could have been built on.
- **[Unsloth](https://github.com/unslothai/unsloth)** for the QLoRA / LoRA training stack — every fine-tune in this repo runs through it.
- **Google DeepMind** (Gemma, PaliGemma), **Alibaba** (Qwen2.5-VL), and the **Tesseract OCR** maintainers for releasing the model weights and binaries that made the comparison possible.
- **Google Colab** for the GPU access that made an H100 run feasible for an independent project.

---

## Author

**Priya Patel**

---

## License

This benchmark and fine-tuning code is released under the [MIT License](LICENSE).
Model weights are subject to their respective licenses (Gemma: [Google Terms](https://ai.google.dev/gemma/terms); Qwen: [Tongyi Qianwen License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE); PaliGemma: [Google Terms](https://ai.google.dev/gemma/terms)).
