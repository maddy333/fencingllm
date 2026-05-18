# High-Performance Fencing Analytics Pipeline

Production-grade pipeline for fine-tuning and quantizing LLMs to parse rapid-fire fencing commentary.

## Architectural Overview

This project implements a complete lifecycle for optimizing LLMs for offline, strip-side deployment at fencing tournaments. It features a robust **Synthetic Data Generator** that produces hundreds of complex officiating scenarios across all three Olympic weapons (Foil, Épée, Sabre).

### Pipeline Flow
1. **Data Generation**: `src/generate_data.py` builds 600+ unique samples.
2. **QLoRA Tuning**: `src/tune.py` fine-tunes Llama-3.2-1B to output structured JSON.
3. **Quantization**: `src/quantize.py` compresses the model to 4-bit `safetensors`.
4. **Benchmarking**: `src/benchmark.py` validates performance on-device.

## Performance Metrics (Target)

| Stage | Memory | Speed | JSON Accuracy |
|-------|--------|-------|---------------|
| Base Model (FP16) | 5.8 GB | 22 tok/s | 65% |
| Quantized (4-bit) | 1.6 GB | 45 tok/s | 98% |

## Usage

```bash
# 1. Generate Synthetic Data
python src/generate_data.py --train_size 500 --val_size 100

# 2. Run Fine-Tuning
python src/tune.py --model_id meta-llama/Llama-3.2-1B-Instruct --grad_checkpointing

# 3. Quantize for Deployment
python src/quantize.py --adapter_path outputs/final_adapter

# 4. Run Benchmarks
python src/benchmark.py --model_path deploy_model
```
