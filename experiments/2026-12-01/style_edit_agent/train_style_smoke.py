"""Four-GPU generator LoRA and style-module training-path verification."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def main():
    """Verify gradients and checkpoints on one real pair; do not claim quality."""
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

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    torch.set_num_threads(2)
    torch.manual_seed(20261201)
    directory = HERE / "style_module_v1/smoke"
    model = AutoModel.from_pretrained(
        snapshot / "checkpoints/acestep-v15-turbo", trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    model.requires_grad_(False)
    model, info = inject_lora_into_dit(
        model, LoRAConfig(r=8, alpha=16, dropout=0.0,
                          target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.decoder.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.decoder.config.use_cache = False
    style = StyleConditionEncoder().to(device)

    class Trainable(torch.nn.Module):
        """Expose only decoder LoRA and reference conditioning to distributed training."""

        def __init__(self):
            super().__init__()
            self.decoder = model.decoder
            self.style = style

        def forward(self, pair, noise, t):
            residual = self.style(pair["reference_latents"].float(),
                                  pair["target_text"].float()).to(pair["encoder"])
            encoder = apply_style_condition(pair["encoder"], pair["text_token_mask"], residual)
            xt = t[:, None, None] * noise + (1 - t[:, None, None]) * pair["target"]
            prediction = self.decoder(
                hidden_states=xt, timestep=t, timestep_r=t,
                attention_mask=torch.ones_like(xt[..., 0]),
                encoder_hidden_states=encoder, encoder_attention_mask=pair["encoder_mask"],
                context_latents=pair["context"])[0]
            return (prediction.float() - (noise - pair["target"]).float()).square().mean()

    module = Trainable()
    trainable = {n: p for n, p in module.named_parameters() if p.requires_grad}
    if any(not (n.startswith("style.") or "lora_" in n) for n in trainable):
        raise RuntimeError("Unexpected base-model trainable parameter")
    optimizer = torch.optim.AdamW(trainable.values(), lr=1e-4)
    wrapper = DistributedDataParallel(module, device_ids=[local_rank])
    pair = {k: v.to(device) for k, v in torch.load(
        directory / "pair.pt", map_location="cpu", weights_only=True).items()}
    start_style = style.output.weight.detach().clone()
    start_lora = {n: p.detach().clone() for n, p in trainable.items() if "lora_B" in n}
    losses, checks = [], []
    torch.manual_seed(20261201 + local_rank)
    for step in range(8):
        optimizer.zero_grad(set_to_none=True)
        t, _ = sample_timesteps(1, device, torch.bfloat16, use_meanflow=False)
        noise = torch.randn_like(pair["target"])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = wrapper(pair, noise, t)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite generator training loss")
        loss.backward()
        missing = [n for n, p in trainable.items() if p.grad is None]
        if missing:
            raise RuntimeError(f"Missing trainable gradients: {missing[:4]}")
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError("Frozen generator has gradients")
        norm = torch.nn.utils.clip_grad_norm_(trainable.values(), 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError("Non-finite generator gradients")
        checks.append({"step": step + 1, "finite_gradients": True,
                       "frozen_base_no_gradients": True,
                       "style_inner_grad_norm": float(style.reference[1].weight.grad.norm())})
        optimizer.step()
        average = loss.detach().float()
        dist.all_reduce(average)
        average /= dist.get_world_size()
        losses.append(float(average))
        if local_rank == 0:
            print(json.dumps({"step": step + 1, "loss": losses[-1]}), flush=True)
    changed = {
        "style_projection_updated": not torch.equal(start_style, style.output.weight),
        "generator_lora_updated": any(not torch.equal(v, trainable[n]) for n, v in start_lora.items())}
    if not all(changed.values()):
        raise RuntimeError("Both style module and generator LoRA must update")
    if local_rank == 0:
        model.decoder.save_pretrained(directory / "generator_lora")
        torch.save({"state_dict": style.state_dict(), "config": style.config},
                   directory / "style_encoder.pt")
    peak = torch.tensor(torch.cuda.max_memory_allocated() / 2**30, device=device)
    peaks = [torch.zeros_like(peak) for _ in range(dist.get_world_size())]
    dist.all_gather(peaks, peak)
    if local_rank == 0:
        result = {"state": "completed", "purpose": "training_path_smoke_only",
                  "steps": 8, "world_size": dist.get_world_size(), "independent_pairs": 1,
                  "replication": "same_pair_across_ranks_distinct_noise_not_formal_dataset",
                  "trainable_parameters": sum(p.numel() for p in trainable.values()),
                  "style_parameters": sum(p.numel() for p in style.parameters()),
                  "losses": losses, "gradient_checks": checks, **changed,
                  "peak_allocated_GiB": [float(x) for x in peaks],
                  "audio_improvement_verified": False, "style_separation_verified": False}
        (directory / "training_result.json").write_text(json.dumps(result, indent=2))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
