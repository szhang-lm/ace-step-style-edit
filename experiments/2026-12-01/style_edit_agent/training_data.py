"""Tokenize instruction supervision and mask all non-assistant tokens."""

import json


class InstructionDataset:
    """Load small JSONL corpora using the same chat template as inference."""

    def __init__(self, path, tokenizer, max_length=1024):
        if max_length < 1:
            raise ValueError("Need a positive token limit")
        self.rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f"Training data is empty: {path}")
        self.samples = []
        for row in self.rows:
            conversation = row["messages"]
            if not conversation or conversation[-1]["role"] != "assistant":
                raise ValueError("Training examples must end with a labeled assistant answer")
            prefix = tokenizer.apply_chat_template(conversation[:-1], tokenize=True,
                                                   add_generation_prompt=True,
                                                   **({"tools": row["chat_template_tools"]} if row.get("chat_template_tools") else {}))
            full = tokenizer.apply_chat_template(conversation, tokenize=True,
                                                 add_generation_prompt=False,
                                                 **({"tools": row["chat_template_tools"]} if row.get("chat_template_tools") else {}))
            if full[:len(prefix)] != prefix:
                raise ValueError("Training/inference prompt token boundaries differ")
            if len(full) > max_length:
                raise ValueError(f"Example too long; do not truncate the answer: {row['id']}")
            labels = [-100] * len(prefix) + full[len(prefix):]
            if not any(value != -100 for value in labels):
                raise ValueError("No supervised answer tokens")
            self.samples.append({"input_ids": full, "attention_mask": [1] * len(full),
                                 "labels": labels})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collator(tokenizer):
    """Pad inputs and labels separately, ignoring padding in the loss."""
    def pack(samples):
        import torch
        length = max(len(sample["input_ids"]) for sample in samples)
        result = {}
        for key, padding in (("input_ids", tokenizer.pad_token_id),
                             ("attention_mask", 0), ("labels", -100)):
            result[key] = torch.tensor([s[key] + [padding] * (length - len(s[key]))
                                        for s in samples], dtype=torch.long)
        return result
    return pack
