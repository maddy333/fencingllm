import json
import logging
from typing import Dict, Any, Tuple
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

class FencingDataLoader:
    """
    DataLoader for Fencing Match Commentary.
    Converts programmatically generated JSONL files into Hugging Face datasets.
    """
    def __init__(self, tokenizer: PreTrainedTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_prompt = (
            "You are a Principal AI for Olympic Fencing Analytics. "
            "Extract structured metrics from the given fencing commentary. "
            "Output must be strictly valid JSON: "
            "{'weapon_type': str, 'initiator': str, 'action_sequence': list[str], "
            "'right_of_way_awarded': bool, 'hit_status': str, 'final_point_recipient': str}."
        )

    def format_to_chat(self, example: Dict[str, Any]) -> Dict[str, Any]:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Extract metrics: {example['commentary']}"},
            {"role": "assistant", "content": example['analytics_output']}
        ]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": prompt}

    def tokenize_fn(self, example: Dict[str, Any]) -> Dict[str, Any]:
        return self.tokenizer(
            example["text"],
            truncation=True,
            max_length=self.max_length,
            padding="max_length"
        )

    def load_and_prepare(self, train_path: str, val_path: str) -> Tuple[Dataset, Dataset]:
        dataset = load_dataset('json', data_files={'train': train_path, 'validation': val_path})
        chat_dataset = dataset.map(self.format_to_chat, remove_columns=['commentary', 'analytics_output'])
        tokenized_dataset = chat_dataset.map(self.tokenize_fn, batched=True, remove_columns=['text'])
        
        def add_labels(example: Dict[str, Any]) -> Dict[str, Any]:
            example["labels"] = example["input_ids"].copy()
            return example
            
        final_dataset = tokenized_dataset.map(add_labels, batched=True)
        return final_dataset['train'], final_dataset['validation']
