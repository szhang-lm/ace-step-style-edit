"""Train independent LoRA, style-only and joint arms on the same screened pilot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v1/pilot_v2"


def main():
    """Use four ranks and fixed validation noise; preserve initial and final checkpoints."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lora", "module", "joint", "text_adapter", "music_adapter", "text_joint", "music_joint", "music_frozen"], required=True)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--reference-delta", action="store_true")
    parser.add_argument("--base-dir", type=Path, default=BASE)
    parser.add_argument("--variant", help="Independent output name; preserve existing arms")
    parser.add_argument("--style-init", type=Path, help="Start from an independently pretrained adapter")
    parser.add_argument("--retention-checkpoint", type=Path,
                        help="Frozen auxiliary head/statistics from independent reference pretraining")
    parser.add_argument("--retention-weight", type=float, default=0.1)
    parser.add_argument("--lora-cross-attention-only", action="store_true")
    args = parser.parse_args()
    base = args.base_dir
    matched_adapter = args.mode in {"text_adapter", "music_adapter", "text_joint", "music_joint", "music_frozen"}
    text_adapter = args.mode in {"text_adapter", "text_joint"}
    use_lora = args.mode in {"lora", "joint", "text_joint", "music_joint", "music_frozen"}
    if args.retention_checkpoint and args.mode not in {"music_adapter", "music_joint"}:
        raise ValueError("Reference retention applies to music adapters only")
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    sys.path.insert(0, str(snapshot))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from transformers import AutoModel
    from acestep.training.configs import LoRAConfig
    from acestep.training.lora_injection import inject_lora_into_dit
    from acestep.training_v2.timestep_sampling import sample_timesteps
    from style_condition import StyleConditionEncoder, apply_style_condition
    from music_style_condition import MusicStyleConditioner, TextStyleConditioner, FrozenMertConditioner, replace_style_caption
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(2)
    dist.init_process_group("nccl")
    device = torch.device("cuda", rank)
    plan = json.loads((base / "plan.json").read_text())
    rows = plan["rows"]
    training = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    if {r["song"] for r in training} & {r["song"] for r in validation}:
        raise ValueError("Song leakage")
    if len(training) < dist.get_world_size():
        raise ValueError("Insufficient independent directions for ranks")
    variant = args.variant or args.mode + ("_reference_delta" if args.reference_delta else "")
    if Path(variant).name != variant:
        raise ValueError("Variant must be a directory name")
    output = base / "training" / variant
    if output.exists():
        raise FileExistsError("Independent arm output exists")
    torch.manual_seed(20261201)
    model = AutoModel.from_pretrained(snapshot / "checkpoints/acestep-v15-turbo",
        trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.requires_grad_(False)
    lora_targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if use_lora:
        if args.lora_cross_attention_only:
            lora_targets = [name for name, module in model.decoder.named_modules()
                            if ".cross_attn." in name and name.rsplit(".", 1)[-1] in lora_targets]
            if not lora_targets:
                raise ValueError("No decoder cross-attention projections found")
        model, _ = inject_lora_into_dit(model, LoRAConfig(r=8, alpha=16, dropout=0.0,
            target_modules=lora_targets))
    model.decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.decoder.config.use_cache = False
    if args.mode == "music_frozen":
        style = FrozenMertConditioner().to(device)
    elif text_adapter:
        style = TextStyleConditioner().to(device)
    elif args.mode in {"music_adapter", "music_joint"}:
        style = MusicStyleConditioner().to(device)
    else:
        style = StyleConditionEncoder(reference_delta=args.reference_delta).to(device) if args.mode != "lora" else None
    if style is not None and args.reference_delta:
        style.output.bias.requires_grad_(False)
    if args.style_init:
        if not matched_adapter:
            raise ValueError("Independent style initialization requires a new adapter mode")
        checkpoint = torch.load(args.style_init, map_location="cpu", weights_only=True)
        if checkpoint["config"] != style.config:
            raise ValueError("Adapter initialization architecture mismatch")
        style.load_state_dict(checkpoint["state_dict"])
    auxiliary_head, teacher_mean, teacher_scale = None, None, None
    if args.retention_checkpoint:
        from train_style_representation import ReferenceRetention
        saved = torch.load(args.retention_checkpoint, map_location="cpu", weights_only=True)
        auxiliary_head = ReferenceRetention(style).reconstruction_head.to(device)
        auxiliary_head.load_state_dict(saved["reconstruction_head"])
        auxiliary_head.requires_grad_(False)
        teacher_mean = saved["teacher_mean"].to(device)
        teacher_scale = saved["teacher_scale"].to(device)

    class Trainable(torch.nn.Module):
        """Apply the same reference residual used in generation before frozen decoder attention."""
        def __init__(self):
            super().__init__()
            self.decoder = model.decoder
            self.style = style
            self.auxiliary_head = auxiliary_head

        def forward(self, pair, noise, t, reference=None, strength=1.0):
            encoder = pair["encoder"]
            encoder_mask = pair["encoder_mask"]
            if matched_adapter:
                features = (pair["detailed_text_features"].float() if text_adapter
                            else pair["music_segment_features"].float())
                tokens = self.style(features)
                encoder, encoder_mask = replace_style_caption(encoder, encoder_mask,
                                                               torch.zeros_like(encoder_mask), tokens)
            elif self.style is not None:
                residual = self.style(pair["reference_latents"].float() if reference is None else reference.float(),
                                      pair["target_text"].float(), strength=strength).to(encoder)
                encoder = apply_style_condition(encoder, pair["text_token_mask"], residual)
            xt = t[:, None, None] * noise + (1 - t[:, None, None]) * pair["target"]
            prediction = self.decoder(hidden_states=xt, timestep=t, timestep_r=t,
                attention_mask=torch.ones_like(xt[..., 0]), encoder_hidden_states=encoder,
                encoder_attention_mask=encoder_mask, context_latents=pair["context"])[0]
            flow_loss = (prediction.float() - (noise - pair["target"]).float()).square().mean()
            if self.auxiliary_head is not None:
                raw_teacher = pair["music_segment_features"].float().mean(1).mean(1)
                target_teacher = (raw_teacher - teacher_mean) / teacher_scale
                retained = self.auxiliary_head(tokens.float().mean(1))
                retention = (retained.float() - target_teacher).square().mean()
                return flow_loss + args.retention_weight * retention
            return flow_loss

    module = Trainable()
    params = {n: p for n, p in module.named_parameters() if p.requires_grad}
    if any(not (n.startswith("style.") or "lora_" in n) for n in params):
        raise RuntimeError("Unexpected trainable base parameters")
    optimizer = torch.optim.AdamW(params.values(), lr=args.lr)
    wrapper = DistributedDataParallel(module, device_ids=[rank])
    pairs = {r["item_id"]: {k: v.to(device) for k, v in torch.load(r["tensor"],
             map_location="cpu", weights_only=True).items()} for r in rows}
    started = time.monotonic()
    def evaluate():
        module.eval()
        measured = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for row in validation:
                pair = pairs[row["item_id"]]
                generator = torch.Generator(device=device).manual_seed(20261203)
                noise = torch.randn(pair["target"].shape, generator=generator, device=device, dtype=torch.bfloat16)
                losses = [float(module(pair, noise, torch.tensor([t], device=device, dtype=torch.bfloat16)))
                          for t in (0.2, 0.5, 0.8)]
                measured.append({"item_id": row["item_id"], "loss": sum(losses) / len(losses)})
        return {"mean_loss": sum(r["loss"] for r in measured) / len(measured), "rows": measured}

    def save_checkpoint(name):
        path = output / name
        path.mkdir(parents=True, exist_ok=True)
        if use_lora:
            model.decoder.save_pretrained(path / "generator_lora")
        if style is not None:
            torch.save({"config": style.config, "state_dict": style.state_dict()}, path / "style_encoder.pt")

    evaluations, losses, sampled = [], [], []
    if rank == 0:
        output.mkdir(parents=True)
        initial = evaluate()
        evaluations.append({"step": 0, **initial})
        save_checkpoint("initial")
        best_loss, best_step = initial["mean_loss"], 0
        save_checkpoint("best")
    dist.barrier()
    for step in range(args.steps):
        # Each four-rank step uses four distinct directions. Shuffle once per
        # complete traversal of the same ten-item training pool.
        order = list(range(len(training)))
        random.Random(20261201 + (step * dist.get_world_size()) // len(training)).shuffle(order)
        item = training[order[(step * dist.get_world_size() + rank) % len(training)]]
        pair = pairs[item["item_id"]]
        module.train()
        torch.manual_seed(20261201 + step * dist.get_world_size() + rank)
        t, _ = sample_timesteps(1, device, torch.bfloat16,
                               data_proportion=model.config.data_proportion,
                               timestep_mu=model.config.timestep_mu,
                               timestep_sigma=model.config.timestep_sigma,
                               use_meanflow=False)
        noise = torch.randn_like(pair["target"])
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = wrapper(pair, noise, t)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        if any(p.grad is None for p in params.values()):
            raise RuntimeError("Missing trainable gradient")
        norm = torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Non-finite gradient norm")
        optimizer.step()
        mean = loss.detach().float()
        dist.all_reduce(mean)
        if rank == 0:
            losses.append(float(mean / dist.get_world_size()))
            sampled.append([training[order[(step * dist.get_world_size() + i) % len(training)]]["item_id"]
                            for i in range(dist.get_world_size())])
            print(json.dumps({"mode": args.mode, "step": step + 1, "loss": losses[-1]}), flush=True)
        if (step + 1) % 16 == 0 or step + 1 == args.steps:
            if rank == 0:
                metric = evaluate()
                evaluations.append({"step": step + 1, **metric})
                if metric["mean_loss"] < best_loss:
                    best_loss, best_step = metric["mean_loss"], step + 1
                    save_checkpoint("best")
                print(json.dumps({"validation_step": step + 1, **metric}), flush=True)
            dist.barrier()
    if rank == 0:
        save_checkpoint("final")
        result = {"state": "completed", "mode": args.mode, "variant": variant,
            "reference_delta": args.reference_delta, "steps": args.steps,
            "world_size": dist.get_world_size(), "training_song_count": len({r["song"] for r in training}),
            "validation_song_count": len({r["song"] for r in validation}), "trainable_parameters": sum(p.numel() for p in params.values()),
            "losses": losses, "validation": evaluations, "best_step": best_step, "best_validation_loss": best_loss,
            "sampled_item_ids_by_rank": sampled, "plan_sha256": hashlib.sha256((base / "plan.json").read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "tensor_sha256": {r["item_id"]: hashlib.sha256(Path(r["tensor"]).read_bytes()).hexdigest() for r in rows},
            "peak_allocated_GiB_rank0": torch.cuda.max_memory_allocated() / 2**30,
            "duration_seconds": time.monotonic() - started, "audio_effectiveness": "requires_generated_holdout_audio"}
        result.update(style_initialization=str(args.style_init) if args.style_init else None,
                      reference_retention_checkpoint=str(args.retention_checkpoint) if args.retention_checkpoint else None,
                      reference_retention_weight=args.retention_weight if args.retention_checkpoint else 0,
                      generator_joint_training=use_lora,
                      representation_frozen=args.mode == "music_frozen",
                      lora_target_modules=lora_targets if use_lora else [],
                      adapter_trainable_parameters=sum(p.numel() for n, p in params.items() if n.startswith("style.")),
                      decoder_trainable_parameters=sum(p.numel() for n, p in params.items() if not n.startswith("style.")),
                      validation_metric="flow_plus_retention_loss" if args.retention_checkpoint else "flow_loss",
                      training_context="cover_only; controlled_generation_must_use_cover_strength1.0")
        (output / "training_result.json").write_text(json.dumps(result, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
