import time
import json
import torch
import logging
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def benchmark(args: argparse.Namespace):
    logger.info(f"Benchmarking model: {args.model_path}")
    
    torch.cuda.reset_peak_memory_stats()
    vram_start = torch.cuda.memory_allocated() / (1024 ** 2)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, device_map="auto")
    
    vram_end = torch.cuda.memory_allocated() / (1024 ** 2)
    logger.info(f"VRAM used by model: {vram_end - vram_start:.2f} MB")

    test_samples = [
        "Foil Bout: Left attacks with a fleche to the torso. Touch.",
        "Epee Bout: Double touch registered on the mask."
    ]
    
    total_tokens = 0
    start_time = time.time()
    valid_jsons = 0
    
    for text in test_samples:
        messages = [{"role": "user", "content": text}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        
        outputs = model.generate(**inputs, max_new_tokens=64)
        gen_tokens = outputs[0][len(inputs["input_ids"][0]):]
        total_tokens += len(gen_tokens)
        
        resp = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        try:
            json.loads(resp)
            valid_jsons += 1
        except:
            pass

    duration = time.time() - start_time
    logger.info(f"Tokens/sec: {total_tokens / duration:.2f}")
    logger.info(f"JSON Pass Rate: {valid_jsons / len(test_samples) * 100:.1f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="deploy_model")
    benchmark(parser.parse_args())
