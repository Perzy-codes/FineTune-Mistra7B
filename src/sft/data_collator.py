"""
Data collator for instruction-tuning. Masks loss on the prompt portion
so the model only learns to generate the completion.
"""

from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from transformers import PreTrainedTokenizer


@dataclass
class InstructionDataCollator:
    tokenizer: PreTrainedTokenizer
    max_seq_length: int = 2048
    label_pad_token_id: int = -100

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids_list, labels_list, attn_list = [], [], []

        for ex in batch:
            prompt = ex["prompt"]
            completion = ex["completion"] + self.tokenizer.eos_token

            prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
            completion_ids = self.tokenizer(completion, add_special_tokens=False)["input_ids"]

            full = prompt_ids + completion_ids
            labels = [self.label_pad_token_id] * len(prompt_ids) + completion_ids

            # Truncate from the left if needed (preserve completion at the end)
            if len(full) > self.max_seq_length:
                overflow = len(full) - self.max_seq_length
                full = full[overflow:]
                labels = labels[overflow:]

            attn = [1] * len(full)
            input_ids_list.append(full)
            labels_list.append(labels)
            attn_list.append(attn)

        # Pad to longest in batch
        max_len = max(len(x) for x in input_ids_list)
        pad_id = self.tokenizer.pad_token_id

        for i in range(len(input_ids_list)):
            pad_n = max_len - len(input_ids_list[i])
            input_ids_list[i] += [pad_id] * pad_n
            labels_list[i] += [self.label_pad_token_id] * pad_n
            attn_list[i] += [0] * pad_n

        return {
            "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
            "attention_mask": torch.tensor(attn_list, dtype=torch.long),
            "labels": torch.tensor(labels_list, dtype=torch.long),
        }
