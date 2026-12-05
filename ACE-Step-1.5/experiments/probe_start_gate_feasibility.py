"""Stage 0 feasibility probe for the start-only, time-only retention gate (2026-12-05).

No training.  For a few held-out Covers80 clips it runs, with gradients enabled:

    per-frame gate g[T]  ->  non-uniform start state  ->  frozen ACE DiT, 8 turbo steps
    ->  frozen VAE decoder  ->  waveform  ->  differentiable chroma loss vs. the source

and reports (1) peak GPU memory and time for forward/backward, (2) whether the
gradient that reaches g is non-uniform in time, i.e. whether a time-only gate has
any learning signal at all.  The gate is a free per-frame parameter initialized to
the uniform budget, so the gradient is exactly dLoss/dg at the uniform baseline.

Start state (same convention as the earlier non-uniform noise experiments):
    path   = t_k * eps + (1 - t_k) * x0            (source at retained timestep t_k)
    z_init = eps + g[t] * (path - eps)             (per-frame mix, g in [0, 1])
    effective noise level per frame: tau[t] = 1 - g[t] * (1 - t_k)
After the start, the DiT runs the unchanged turbo schedule with no injection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from experiments.dynamic_controller_rollout import TURBO_SCHEDULE, predict_velocity

FRAME_RATE = 25  # ACE-Step 1.5 VAE latent frames per second
SAMPLE_RATE = 48000


def parse_args() -> argparse.Namespace:
    """Read data index, device, clip length and probe options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True,
                        help="Covers80 cache index.json (cache/ or cache_genre/)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--songs", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--offset-seconds", type=float, default=0.0)
    parser.add_argument("--budget", type=float, default=0.3,
                        help="uniform gate value g used as the probe point")
    parser.add_argument("--retain-timestep", type=float, default=0.375)
    parser.add_argument("--checkpoint", action="store_true",
                        help="gradient-checkpoint every DiT step")
    parser.add_argument("--noise-seeds", type=int, default=4,
                        help="independent noise draws per clip; signal = what they agree on")
    parser.add_argument("--seed", type=int, default=20261205)
    return parser.parse_args()


def initialize_handler(device: str):
    """Load ACE-Step turbo on the requested device (the shared helper is MPS-only)."""
    from acestep.handler import AceStepHandler

    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=str(Path(__file__).resolve().parents[1]),
        config_path="acestep-v15-turbo", device=device, use_flash_attention=False,
        compile_model=False, offload_to_cpu=False, offload_dit_to_cpu=False,
        quantization=None, use_mlx_dit=False,
    )
    if not ok:
        raise RuntimeError(status)
    return handler


def chroma_filter(n_fft: int) -> torch.Tensor:
    """12 x (n_fft//2+1) pitch-class filterbank (librosa's, fixed, not learned)."""
    import librosa

    return torch.from_numpy(librosa.filters.chroma(sr=SAMPLE_RATE, n_fft=n_fft)).float()


def chroma(wave: torch.Tensor, bank: torch.Tensor, n_fft: int = 4096,
           hop: int = 1920) -> torch.Tensor:
    """Differentiable chroma [frames, 12] of a mono 48 kHz waveform; hop = 1 latent frame."""
    window = torch.hann_window(n_fft, device=wave.device)
    spec = torch.stft(wave, n_fft, hop, window=window, return_complex=True).abs().square()
    out = (bank.to(wave.device) @ spec).T
    return out / out.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def decode(vae, latent: torch.Tensor) -> torch.Tensor:
    """VAE-decode [1, T, C] latents to a mono float32 waveform."""
    dtype = next(vae.parameters()).dtype
    audio = vae.decode(latent.transpose(1, 2).to(dtype)).sample
    return audio.float().mean(dim=1)[0]


def crop(pair: dict[str, torch.Tensor], start: int, frames: int,
         dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Crop time-aligned tensors; encoder conditioning is kept whole."""
    out = {}
    for name, value in pair.items():
        if name in ("source", "target", "context"):
            value = value[:, start:start + frames]
        out[name] = value.to(dtype) if value.is_floating_point() else value
    return out


def rollout(decoder, pair, gate, noise, retain_t, use_checkpoint):
    """Start-only per-frame injection followed by the unchanged turbo schedule."""
    source = pair["source"]
    path = retain_t * noise + (1.0 - retain_t) * source
    state = noise + gate[None, :, None].to(noise.dtype) * (path - noise)
    for index, current in enumerate(TURBO_SCHEDULE):
        def step(s, t=current):
            return predict_velocity(decoder, s, pair, 0, t)
        velocity = checkpoint(step, state, use_reentrant=False) if use_checkpoint else step(state)
        following = TURBO_SCHEDULE[index + 1] if index + 1 < len(TURBO_SCHEDULE) else 0.0
        state = state - (current - following) * velocity
    return state


def summarize_gradient(grad: np.ndarray, envelope: np.ndarray) -> dict[str, float]:
    """How non-uniform the per-frame gradient is, and how it tracks source loudness."""
    mag = np.abs(grad)
    smooth = np.convolve(mag, np.ones(5) / 5, mode="same")
    return {
        "grad_mean": float(grad.mean()),
        "grad_abs_mean": float(mag.mean()),
        "grad_time_cv": float(grad.std() / (mag.mean() + 1e-12)),
        "frac_retain_helps": float((grad < 0).mean()),  # dLoss/dlogit < 0: retaining more lowers loss
        "grad_top10pct_share": float(np.sort(mag)[-max(1, len(mag) // 10):].sum() / mag.sum()),
        "corr_absgrad_rms": float(np.corrcoef(smooth, envelope)[0, 1]),
    }


def main() -> None:
    """Probe memory, time and per-frame gradient structure on a few clips."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    handler = initialize_handler(args.device)
    decoder = handler.model.decoder.eval().requires_grad_(False)
    vae = handler.vae.eval().requires_grad_(False)
    dtype = next(decoder.parameters()).dtype
    bank = chroma_filter(4096)
    frames = int(round(args.seconds * FRAME_RATE))
    start = int(round(args.offset_seconds * FRAME_RATE))
    records = [r for r in json.loads(args.index.read_text(encoding="utf-8"))
               if r["split"] == args.split][: args.songs]
    results = []
    for number, record in enumerate(records):
        cached = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
        pair = {k: v.to(device) for k, v in crop(cached, start, frames, dtype).items()}
        with torch.no_grad():
            src_wave = decode(vae, pair["source"])
            src_chroma = chroma(src_wave, bank)
            rms = src_wave.unfold(0, 1920, 1920).square().mean(-1).sqrt().cpu().numpy()
        grads = []
        for seed_index in range(args.noise_seeds):
            generator = torch.Generator(device="cpu").manual_seed(
                args.seed + 1000 * number + seed_index)
            noise = torch.randn(pair["source"].shape, generator=generator).to(device, dtype)
            logit = math.log(args.budget / (1.0 - args.budget))
            gate_logits = torch.full((pair["source"].shape[1],), logit, device=device,
                                     requires_grad=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            tic = time.time()
            output = rollout(decoder, pair, torch.sigmoid(gate_logits), noise,
                             args.retain_timestep, args.checkpoint)
            out_chroma = chroma(decode(vae, output), bank)
            n = min(len(out_chroma), len(src_chroma))
            loss = (1.0 - F.cosine_similarity(out_chroma[:n], src_chroma[:n], dim=-1)).mean()
            if device.type == "cuda":
                torch.cuda.synchronize()
            forward_s = time.time() - tic
            tic = time.time()
            loss.backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            backward_s = time.time() - tic
            grad = gate_logits.grad.detach().float().cpu().numpy()
            grads.append(grad)
            m = min(len(grad), len(rms))
            entry = {
                "song": record["song"], "noise_seed": seed_index,
                "frames": int(pair["source"].shape[1]), "chroma_loss": loss.item(),
                "forward_s": forward_s, "backward_s": backward_s,
                "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30
                                if device.type == "cuda" else None),
                **summarize_gradient(grad[:m], rms[:m]),
            }
            results.append(entry)
            print(json.dumps(entry, ensure_ascii=False), flush=True)
            del output, loss, gate_logits
            if device.type == "cuda":
                torch.cuda.empty_cache()
        stack = np.stack(grads)
        np.save(args.output_dir / f"{record['song']}_grads.npy", stack)
        np.save(args.output_dir / f"{record['song']}_rms.npy", rms)
        if len(grads) > 1:
            corr = np.corrcoef(stack)
            pairs = corr[np.triu_indices(len(grads), 1)]
            mean_grad = stack.mean(axis=0)
            m = min(len(mean_grad), len(rms))
            consistency = {
                "song": record["song"], "summary": "across_noise_seeds",
                "seed_pair_corr_mean": float(pairs.mean()),
                "seed_pair_corr_min": float(pairs.min()),
                "mean_grad": summarize_gradient(mean_grad[:m], rms[:m]),
            }
            results.append(consistency)
            print(json.dumps(consistency, ensure_ascii=False), flush=True)
        del pair
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "results": results}
    (args.output_dir / "feasibility_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
