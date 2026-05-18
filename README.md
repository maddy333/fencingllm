# Fencing Analytics Pipeline

Production-grade LLM fine-tuning and quantization pipeline built for real-time fencing analytics, officiating interpretation, and strip-side deployment.

This project focuses on training lightweight language models to understand rapid fencing commentary and return structured JSON outputs for downstream analytics systems.

---

## Overview

The pipeline provides a full end-to-end workflow for:

* Synthetic fencing data generation
* QLoRA fine-tuning of open-source LLMs
* 4-bit quantization for edge deployment
* Benchmarking latency and JSON accuracy
* Optimizing models for tournament-side inference

The system is designed around all three Olympic fencing weapons:

* Foil
* Épée
* Sabre

---

# Architecture

```text
                 ┌────────────────────┐
                 │ Synthetic Data Gen │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ JSONL Train/Val    │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ QLoRA Fine-Tuning  │
                 │ Llama 3.2 1B       │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Adapter Merge      │
                 │ + 4-bit Quantize   │
                 └─────────┬──────────┘
                           │
                           ▼
                 ┌────────────────────┐
                 │ Edge Deployment    │
                 │ Benchmarking       │
                 └────────────────────┘
```

---

# Features

## Synthetic Data Generation

Generates structured fencing commentary datasets covering:

* Right-of-way situations
* Double touches
* Counterattacks
* Fleches
* Parries and ripostes
* Referee-style officiating language
* Multi-weapon terminology

## QLoRA Fine-Tuning

Efficient parameter tuning using:

* LoRA adapters
* 4-bit NF4 quantization
* Gradient checkpointing
* Flash Attention support
* Hugging Face Transformers + TRL

## Deployment Quantization

Compresses tuned models into efficient 4-bit inference-ready checkpoints using:

* BitsAndBytes
* SafeTensors
* NF4 quantization
* Adapter merging

## Benchmarking

Measures:

* VRAM usage
* Tokens/sec
* Structured JSON accuracy
* Inference throughput

---

# Repository Structure

```bash
.
├── configs/
│   ├── lora_config.json
│   └── quant_config.json
│
├── data/
│   ├── train.jsonl
│   └── val.jsonl
│
├── src/
│   ├── benchmark.py
│   ├── data_loader.py
│   ├── generate_data.py
│   ├── quantize.py
│   ├── tune.py
│   └── __init__.py
│
├── tests/
│   └── test_pipeline.py
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

# Tech Stack

## Core ML

* PyTorch
* Hugging Face Transformers
* PEFT
* TRL
* BitsAndBytes
* Accelerate

## Optimization

* QLoRA
* NF4 Quantization
* Flash Attention 2
* Gradient Checkpointing

## Model

Default training target:

```text
meta-llama/Llama-3.2-1B-Instruct
```

---

# Installation

## Clone Repository

```bash
git clone https://github.com/maddy333/fencingllm.git
cd fencingllm
```

## Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Pipeline Usage

## 1. Generate Synthetic Dataset

```bash
python src/generate_data.py \
  --train_size 500 \
  --val_size 100
```

This generates:

```text
/data/train.jsonl
/data/val.jsonl
```

---

## 2. Run QLoRA Fine-Tuning

```bash
python src/tune.py \
  --model_id meta-llama/Llama-3.2-1B-Instruct \
  --grad_checkpointing
```

### Optional Arguments

| Argument           | Description             |
| ------------------ | ----------------------- |
| `--batch_size`     | Per-device batch size   |
| `--grad_accum`     | Gradient accumulation   |
| `--max_steps`      | Total training steps    |
| `--learning_rate`  | Optimizer learning rate |
| `--use_flash_attn` | Enable Flash Attention  |

---

## 3. Merge + Quantize Model

```bash
python src/quantize.py \
  --adapter_path outputs/final_adapter
```

Output:

```text
/deploy_model
```

Containing:

* Quantized weights
* Tokenizer
* SafeTensor artifacts

---

## 4. Benchmark Inference

```bash
python src/benchmark.py \
  --model_path deploy_model
```

Benchmarks:

* VRAM usage
* Tokens/sec
* JSON validity rate

---

# Example Input

```text
Foil Bout: Left attacks with a fleche to the torso. Touch.
```

# Example Output

```json
{
  "weapon": "foil",
  "action": "fleche",
  "target": "torso",
  "scoring": true,
  "priority": "left"
}
```

---

# Configuration

## LoRA Configuration

`configs/lora_config.json`

Controls:

* Rank
* Alpha
* Dropout
* Target modules

## Quantization Configuration

`configs/quant_config.json`

Controls:

* NF4 mode
* Double quantization
* Compute dtype

---

# Performance Targets

| Stage           | Memory Usage | Speed     | JSON Accuracy |
| --------------- | ------------ | --------- | ------------- |
| FP16 Base Model | ~5.8 GB      | ~22 tok/s | ~65%          |
| Quantized 4-bit | ~1.6 GB      | ~45 tok/s | ~98%          |

---

# Use Cases

## Tournament Analytics

* Real-time commentary parsing
* Referee decision analysis
* Touch event extraction
* Match summarization

## Edge Deployment

Designed for:

* Laptops
* Small GPUs
* Offline tournament environments
* Portable strip-side systems

## Research

Useful for:

* Sports AI
* Structured generation
* Low-resource LLM deployment
* Domain-specific language adaptation

---

# Testing

Run tests using:

```bash
pytest tests/
```

---

# Future Improvements

* Multi-modal video + commentary fusion
* Real-time audio transcription
* Live referee assistance
* Tactical prediction models
* Mobile deployment
* GGUF export support
* vLLM inference backend
* Tournament dashboard integration


