# NewsGen-NV

GPU-optimised, category-conditioned news description generation using **LoRA** fine-tuning of [`Qwen/Qwen3-0.6B`](https://huggingface.co/Qwen/Qwen3-0.6B) on the HuffPost *News Category Dataset v3*.

## Overview

Given a news **category** and **headline**, NewsGen-NV generates a concise article description:

```text
Category: TECH
Headline: New chip design cuts data-centre energy use
Description:
```

### Key Features
- **Completion-only loss**: Prompt tokens are masked with `-100` so cross-entropy loss is computed only on the target description and EOS token.
- **EOS supervision & repetition control**: Appends `eos_token_id` to every training target and applies `repetition_penalty` at decoding to prevent looping outputs.
- **GPU-aware mixed precision**: Uses `bf16` + TF32 on Ampere+ NVIDIA GPUs, `fp16` on T4/Volta/Turing, and falls back gracefully to `fp32` CPU smoke-test mode when no CUDA GPU is available.
- **LoRA on all linear projections**: Targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` (`r=16`, `lora_alpha=32`, ~1.67% trainable parameters).
- **Evaluation & telemetry**: Logs NVIDIA NVML telemetry (GPU utilization, power draw, temperature, VRAM), validation perplexity (base vs. fine-tuned), ROUGE-1/2/L, `distinct-1/2`, and 4-gram repetition rate.
- **Deployment benchmarking**: Benchmarks unmerged LoRA vs. `merge_and_unload()` merged weights, saves a standard Hugging Face checkpoint, exports `results.json` and `figures.png`, and launches a Gradio demo.

## Quickstart

### 1. Google Colab (Recommended — NVIDIA GPU)
1. Open `NewsGen_NVIDIA_Qwen3_LoRA.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU** (or L4 / A100).
3. Download `News_Category_Dataset_v3.json` from the Kaggle [News Category Dataset](https://www.kaggle.com/datasets/rmisra/news-category-dataset) and upload it when prompted in Section 2.
4. Run all cells.

### 2. Local Setup
```bash
pip install -r requirements.txt
jupyter notebook NewsGen_NVIDIA_Qwen3_LoRA.ipynb
```
Place `News_Category_Dataset_v3.json` in the repository root (or `~/Downloads` / `~/Desktop`). If no NVIDIA GPU is detected, the notebook automatically runs in CPU smoke-test mode (`16` train / `8` val / `8` test rows).

## Outputs
Running the notebook writes artifacts to `newsgen_nv_out/`:
- `results.json` — environment, config, perplexity, ROUGE/diversity metrics, and throughput benchmarks
- `figures.png` — training/validation loss, NVML telemetry, and inference throughput plots
- `adapter/` & `merged/` — saved LoRA adapter and merged Hugging Face checkpoint (excluded from Git via `.gitignore`)
