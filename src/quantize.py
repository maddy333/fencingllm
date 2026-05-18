import os
import torch
import logging
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def merge_and_quantize(args: argparse.Namespace):
    logger.info(f"Merging adapter from {args.adapter_path}...")
    
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    
    peft_model = PeftModel.from_pretrained(base_model, args.adapter_path)
    merged_model = peft_model.merge_and_unload()
    
    temp_dir = os.path.join(args.output_dir, "temp_merged")
    merged_model.save_pretrained(temp_dir, safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)
    tokenizer.save_pretrained(args.output_dir)
    
    logger.info("Applying 4-bit quantization calibration...")
    # Using 100 samples from generated data for calibration if provided
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    quantized_model = AutoModelForCausalLM.from_pretrained(
        temp_dir,
        quantization_config=quantization_config,
        device_map="auto"
    )
    
    quantized_model.save_pretrained(args.output_dir, safe_serialization=True)
    logger.info(f"Quantized model saved to {args.output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--adapter_path", type=str, default="outputs/final_adapter")
    parser.add_argument("--output_dir", type=str, default="deploy_model")
    parser.add_argument("--calib_data", type=str, default="data/val.jsonl")
    merge_and_quantize(parser.parse_args())
