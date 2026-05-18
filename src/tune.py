import os
import json
import torch
import logging
import argparse
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from src.data_loader import FencingDataLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train(args: argparse.Namespace):
    logger.info(f"Starting QLoRA tuning pipeline on {args.model_id}...")
    
    with open(args.lora_config, 'r') as f:
        lora_cfg = json.load(f)
    with open(args.quant_config, 'r') as f:
        quant_cfg = json.load(f)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"]
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    tokenizer.pad_token = tokenizer.eos_token
    if not tokenizer.chat_template:
        tokenizer.chat_template = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2" if args.use_flash_attn else "sdpa",
        torch_dtype=torch.bfloat16
    )

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_checkpointing)
    peft_config = LoraConfig(**lora_cfg)
    model = get_peft_model(model, peft_config)

    data_loader = FencingDataLoader(tokenizer, max_length=args.max_length)
    train_ds, val_ds = data_loader.load_and_prepare(args.train_data, args.val_data)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=args.warmup_steps,
        learning_rate=args.learning_rate,
        bf16=True,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        max_steps=args.max_steps,
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
        max_seq_length=args.max_length,
        tokenizer=tokenizer,
    )

    if args.grad_checkpointing:
        model.config.use_cache = False

    trainer.train()
    trainer.model.save_pretrained(os.path.join(args.output_dir, "final_adapter"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "final_adapter"))
    logger.info("Tuning complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="meta-llama/Llama-3.2-1B-Instruct")
    parser.add_argument("--train_data", type=str, default="data/train.jsonl")
    parser.add_argument("--val_data", type=str, default="data/val.jsonl")
    parser.add_argument("--lora_config", type=str, default="configs/lora_config.json")
    parser.add_argument("--quant_config", type=str, default="configs/quant_config.json")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--warmup_steps", type=int, default=5)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--use_flash_attn", action="store_true")
    train(parser.parse_args())
