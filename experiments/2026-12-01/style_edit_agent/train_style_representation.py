"""Pretrain reference-information retention independently of ACE.

This small development task is not supervised genre/style training. It preserves
frozen MERT statistics across disjoint reference views and diagnoses compression.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.nn.functional import all_gather

from music_style_condition import MusicStyleConditioner

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/text_audio_pilot"


class ReferenceRetention(nn.Module):
    """Train the exported adapter plus an auxiliary reconstruction head."""

    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self.reconstruction_head = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 1536))

    def forward(self, features, mask):
        tokens = self.adapter(features, mask)
        return self.reconstruction_head(tokens.mean(1))


def retention_loss(prediction, target, *, temperature=0.15, distributed=False):
    """Reconstruct standardized frozen features and distinguish batch references."""
    if distributed:
        prediction = torch.cat(all_gather(prediction), 0)
        target = torch.cat(all_gather(target), 0)
    reconstruction = (prediction - target).square().mean()
    predicted = nn.functional.normalize(prediction, dim=-1)
    expected = nn.functional.normalize(target, dim=-1)
    matching = nn.functional.cross_entropy(predicted @ expected.T / temperature,
                                          torch.arange(len(prediction), device=prediction.device))
    return reconstruction + 0.1 * matching, reconstruction, matching


def batch_views(records, indices, *, step, rank, device):
    """Augment with a disjoint window partition; never pair different recordings."""
    inputs, targets = [], []
    generator = torch.Generator().manual_seed(20261202 + step * 19 + rank)
    for i in indices:
        feature = records[i]
        order = torch.randperm(len(feature), generator=generator)
        cut = len(feature) // 2
        inputs.append(feature[order[:cut]])
        targets.append(feature[order[cut:]].mean(0).mean(0))
    length = max(len(x) for x in inputs)
    padded = torch.zeros(len(inputs), length, 13, 1536)
    mask = torch.zeros(len(inputs), length, dtype=torch.bool)
    for i, feature in enumerate(inputs):
        padded[i, :len(feature)] = feature
        mask[i, :len(feature)] = True
    return padded.to(device), mask.to(device), torch.stack(targets).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or args.base_dir / "representation_pretraining"
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group("nccl")
    device = torch.device("cuda", rank)
    if rank == 0:
        if output.exists():
            raise FileExistsError("Use a new independent pretraining directory")
        output.mkdir(parents=True)
    dist.barrier()
    plan_path = args.base_dir / "plan.json"
    plan = json.loads(plan_path.read_text())
    training = [r for r in plan["rows"] if r["split"] == "train"]
    validation = [r for r in plan["rows"] if r["split"] == "validation"]
    if {r["song"] for r in training} & {r["song"] for r in validation}:
        raise ValueError("Song split leakage")
    train_features = [torch.load(r["music_features"], weights_only=True, map_location="cpu")["segment_features"].float()
                      for r in training]
    validation_features = [torch.load(r["music_features"], weights_only=True, map_location="cpu")["segment_features"].float()
                           for r in validation]
    # Every normalization statistic uses training references only.
    teachers = torch.stack([feature.mean(0).mean(0) for feature in train_features]).to(device)
    teacher_mean = teachers.mean(0)
    teacher_scale = teachers.std(0, unbiased=False).clamp_min(0.01)
    initial = torch.load(args.base_dir / "training/music_adapter/initial/style_encoder.pt",
                         weights_only=True, map_location="cpu")
    torch.manual_seed(20261202)
    adapter = MusicStyleConditioner(**initial["config"])
    adapter.load_state_dict(initial["state_dict"])
    module = ReferenceRetention(adapter).to(device)
    wrapper = DistributedDataParallel(module, device_ids=[rank])
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr)
    per_rank = len(training) // dist.get_world_size()
    if per_rank < 2:
        raise ValueError("Need at least two distinct training references per rank")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    def evaluate():
        module.eval()
        with torch.no_grad():
            values, masks, target = batch_views(validation_features, list(range(len(validation))),
                                               step=0, rank=0, device=device)
            target = (target - teacher_mean) / teacher_scale
            predicted = module(values, masks)
            total, reconstruction, matching = retention_loss(predicted, target)
        return {"loss": float(total), "reconstruction": float(reconstruction), "matching": float(matching)}

    losses = []
    validation_scores = []
    sampled = []
    if rank == 0:
        validation_scores.append({"step": 0, **evaluate()})
    dist.barrier()
    started = time.monotonic()
    for step in range(args.steps):
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(20261202 + step)).tolist()
        indices = order[rank * per_rank:(rank + 1) * per_rank]
        values, mask, target = batch_views(train_features, indices, step=step, rank=rank, device=device)
        target = (target - teacher_mean) / teacher_scale
        module.train()
        optimizer.zero_grad(set_to_none=True)
        predicted = wrapper(values, mask)
        total, reconstruction, matching = retention_loss(predicted, target, distributed=True)
        if not torch.isfinite(total):
            raise RuntimeError("Nonfinite reference loss")
        total.backward()
        for name, parameter in module.named_parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f"Missing or nonfinite gradient: {name}")
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        optimizer.step()
        if rank == 0:
            record = {"step": step + 1, "loss": float(total),
                      "reconstruction": float(reconstruction), "matching": float(matching)}
            losses.append(record)
            sampled.append([training[i]["item_id"] for i in order[:per_rank * dist.get_world_size()]])
            print(json.dumps(record), flush=True)
        if (step + 1) % 40 == 0 or step + 1 == args.steps:
            if rank == 0:
                validation_scores.append({"step": step + 1, **evaluate()})
            dist.barrier()
    if rank == 0:
        torch.save({"config": adapter.config, "state_dict": adapter.state_dict()}, output / "style_encoder.pt")
        torch.save({"reconstruction_head": module.reconstruction_head.state_dict(),
                    "teacher_mean": teacher_mean.cpu(), "teacher_scale": teacher_scale.cpu()},
                   output / "auxiliary_teacher_head.pt")
        result = {"state": "completed", "protocol": "reference_retention_pretrain_v1",
                  "steps": args.steps, "world_size": dist.get_world_size(),
                  "training_songs": len(plan["training_songs"]), "validation_songs": len(plan["validation_songs"]),
                  "adapter_parameters": sum(p.numel() for p in adapter.parameters()),
                  "auxiliary_head_parameters": sum(p.numel() for p in module.reconstruction_head.parameters()),
                  "ACE_loaded": False, "style_labels": 0,
                  "losses": losses, "validation": validation_scores, "sampled_item_ids": sampled,
                  "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                  "duration_seconds": time.monotonic() - started,
                  "peak_allocated_GiB_rank0": torch.cuda.max_memory_allocated(device) / 2 ** 30,
                  "scope": "reference_information_retention_development; not_verified_style_representation"}
        (output / "training_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
