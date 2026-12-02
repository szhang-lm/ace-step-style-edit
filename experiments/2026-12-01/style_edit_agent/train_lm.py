"""Train an assistant-only LoRA objective with four-card distributed PyTorch."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from training_data import InstructionDataset, collator

HERE = Path(__file__).resolve().parent


def main():
    """Check local model/data first; a smoke run is not a method effectiveness claim."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=HERE / "models/Qwen2.5-3B-Instruct")
    parser.add_argument("--train-data", type=Path, default=HERE / "data/seed_train.jsonl")
    parser.add_argument("--validation-data", type=Path, default=HERE / "data/seed_validation.jsonl")
    parser.add_argument("--output", type=Path, default=HERE / "training/stage1_smoke")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--purpose", choices=("engineering_smoke", "formal_stage1", "formal_stage2"),
                        default="engineering_smoke")
    parser.add_argument("--resume-adapter", type=Path)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or not (args.model / "download_verified.json").is_file():
        raise ValueError("Need positive steps and a fully verified local model")
    if not args.validate_only and (args.output / "adapter_config.json").exists():
        raise ValueError("Existing adapter output; choose a new directory")
    import torch
    import torch.distributed as dist
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import DataLoader, DistributedSampler
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(20261201)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    training = InstructionDataset(args.train_data, tokenizer, max_length=args.max_length)
    validation = InstructionDataset(args.validation_data, tokenizer, max_length=args.max_length)
    train_families = {r["family_id"] for r in training.rows}
    validation_families = {r["family_id"] for r in validation.rows}
    if train_families & validation_families:
        raise ValueError("Semantic families leak between train and validation")
    for key in ("song_id", "trajectory_id"):
        left = {r[key] for r in training.rows if r.get(key)}
        right = {r[key] for r in validation.rows if r.get(key)}
        if left & right:
            raise ValueError(f"Training/validation leakage: {key}")
    if args.purpose != "engineering_smoke":
        if args.max_length > 6144:
            raise ValueError("First-version formal training supports at most 6144 tokens")
        for row in training.rows + validation.rows:
            if not row.get("song_id"):
                raise ValueError("Formal training needs song-bound examples")
            from automated_labels import validate_training_label
            validate_training_label(row)
    if args.validate_only:
        print(json.dumps({"train": len(training), "validation": len(validation),
                          "max_tokens": max(len(s["input_ids"]) for s in training.samples),
                          "max_tokens_validation": max(len(s["input_ids"]) for s in validation.samples),
                          "max_length": args.max_length, "purpose": args.purpose,
                          "assistant_masking": "checked", "family_leakage": False,
                          "song_and_trajectory_leakage": False}))
        return
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires an authorized CUDA GPU")
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(2)
    if world_size > 1:
        dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    base.config.use_cache = False
    if args.resume_adapter:
        model = PeftModel.from_pretrained(base, args.resume_adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=args.rank, lora_alpha=2 * args.rank,
            lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                              "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM", bias="none"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    wrapped = DistributedDataParallel(model, device_ids=[local_rank],
              find_unused_parameters=False) if world_size > 1 else model
    sampler = DistributedSampler(training, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(training, batch_size=1, sampler=sampler, collate_fn=collator(tokenizer))
    val_loader = DataLoader(validation, batch_size=1, collate_fn=collator(tokenizer))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=0.01)
    args.output.mkdir(parents=True, exist_ok=True)
    step, epoch, losses = 0, 0, []
    started = time.time()
    while step < args.steps:
        sampler.set_epoch(epoch)
        wrapped.train()
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = wrapped(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            step += 1
            measured = loss.detach().float()
            if world_size > 1:
                dist.all_reduce(measured)
                measured /= world_size
            if rank == 0:
                losses.append(float(measured))
                print(json.dumps({"step": step, "loss": float(measured)}), flush=True)
            if step >= args.steps:
                break
        epoch += 1
    if world_size > 1:
        dist.barrier()
    if rank == 0:
        model.eval()
        numerator = denominator = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                count = int((batch["labels"][:, 1:] != -100).sum())
                numerator += float(model(**batch).loss) * count
                denominator += count
        model.save_pretrained(args.output)
        tokenizer.save_pretrained(args.output)
        result = {"steps": step, "world_size": world_size, "trainable_parameters": trainable,
                  "train_examples": len(training), "validation_examples": len(validation),
                  "validation_token_loss": numerator / denominator,
                  "training_losses": losses, "duration_seconds": time.time() - started,
                  "base_model": str(args.model), "model_revision": json.loads(
                      (args.model / "download_verified.json").read_text())["revision"],
                  "data_sha256": hashlib.sha256(args.train_data.read_bytes()).hexdigest(),
                  "max_length": args.max_length, "purpose": args.purpose,
                  "gradient_checkpointing": args.gradient_checkpointing,
                  "peak_allocated_GiB_rank0": torch.cuda.max_memory_allocated(device) / 2**30,
                  "validation_data_sha256": hashlib.sha256(args.validation_data.read_bytes()).hexdigest(),
                  "label_status_counts": {status: sum(r.get("review_status") == status for r in training.rows)
                                          for status in sorted({r.get("review_status", "unspecified") for r in training.rows})},
                  "performance_claim": "requires_independent_evaluation"}
        (args.output / "training_result.json").write_text(json.dumps(result, indent=2))
        print("TRAINING_COMPLETE " + args.purpose, flush=True)
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
