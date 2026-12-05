"""Stage 0 (lyrics version): does a start-only time gate have a stable vocal-located signal?

For Covers80 clips that contain BOTH sung and accompaniment-only stretches:

    per-frame gate g[T] -> start state -> frozen ACE DiT (8 turbo steps)
    -> frozen VAE decoder -> waveform -> frozen Qwen3-ASR teacher-forced on the
       source transcript -> lyrics cross-entropy

The gate is a free per-frame parameter at the uniform budget, so its gradient is
dLyricsLoss/dg at the uniform baseline.  Averaged over several noise draws, a
useful time-only gate needs this gradient to (a) agree between independent
halves of the draws and (b) say "retain more" mainly where the source sings.
Vocal frames come from HTDemucs on the VAE-decoded source, at 25 Hz.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments.lyrics_asr_loss import LyricsAsrLoss
from experiments.probe_start_gate_feasibility import crop, decode, initialize_handler, rollout

FRAME_RATE = 25
HOP_48K = 48000 // FRAME_RATE  # 1920 samples = one latent frame


def parse_args() -> argparse.Namespace:
    """Read data, model paths, clip selection and probe options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="manifest_asr.json with transcript_a per song")
    parser.add_argument("--asr-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--songs", type=int, default=4)
    parser.add_argument("--noise-seeds", type=int, default=8)
    parser.add_argument("--budget", type=float, default=0.3)
    parser.add_argument("--retain-timestep", type=float, default=0.375)
    parser.add_argument("--vocal-db", type=float, default=-30.0,
                        help="vocal frame if vocal-stem RMS is within this many dB of its max")
    parser.add_argument("--min-vocal-frac", type=float, default=0.25)
    parser.add_argument("--max-vocal-frac", type=float, default=0.75)
    parser.add_argument("--min-gap-seconds", type=float, default=2.0,
                        help="required longest accompaniment-only run")
    parser.add_argument("--min-words", type=int, default=8)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--seed", type=int, default=20261205)
    return parser.parse_args()


def vocal_mask(separator, wave48_stereo: torch.Tensor, frames: int,
               threshold_db: float) -> tuple[np.ndarray, np.ndarray]:
    """HTDemucs vocal activity per latent frame: (mask[frames], vocal_db[frames])."""
    from demucs.apply import apply_model
    import torchaudio

    mix = torchaudio.functional.resample(wave48_stereo.float().cpu(), 48000,
                                         separator.samplerate)
    with torch.no_grad():
        stems = apply_model(separator, mix[None], device="cpu", progress=False)[0]
    vocals = stems[separator.sources.index("vocals")].mean(0)
    vocals = torchaudio.functional.resample(vocals, separator.samplerate, 48000)
    usable = min(frames * HOP_48K, vocals.shape[-1] // HOP_48K * HOP_48K)
    rms = vocals[:usable].reshape(-1, HOP_48K).square().mean(-1).sqrt()
    db = 20 * torch.log10(rms.clamp_min(1e-8))
    db = (db - db.max()).numpy()
    db = np.pad(db, (0, frames - len(db)), constant_values=-120.0)
    smooth = np.convolve(db, np.ones(5) / 5, mode="same")  # 0.2 s
    return (smooth > threshold_db), db


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True."""
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def auc(score: np.ndarray, positive: np.ndarray) -> float:
    """P(score at a vocal frame > score at a non-vocal frame) (Mann-Whitney)."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def smooth(x: np.ndarray, width: int = 5) -> np.ndarray:
    """Moving average over ``width`` frames."""
    return np.convolve(x, np.ones(width) / width, mode="same")


def gradient_summary(grads: np.ndarray, vocal: np.ndarray) -> dict[str, float]:
    """Seed agreement and vocal localization of 'retain more lowers the lyrics loss'."""
    helps = -grads  # >0: raising g at this frame lowers the loss
    mean = helps.mean(axis=0)
    half_a, half_b = helps[0::2].mean(axis=0), helps[1::2].mean(axis=0)
    per_seed = [auc(smooth(h), vocal) for h in helps]
    return {
        "split_half_corr": float(np.corrcoef(smooth(half_a), smooth(half_b))[0, 1]),
        "seed_pair_corr_mean": float(np.corrcoef(helps)[np.triu_indices(len(helps), 1)].mean()),
        "auc_vocal_mean_grad": auc(smooth(mean), vocal),
        "auc_vocal_half_a": auc(smooth(half_a), vocal),
        "auc_vocal_half_b": auc(smooth(half_b), vocal),
        "auc_vocal_per_seed_mean": float(np.nanmean(per_seed)),
        "helps_vocal_mean": float(mean[vocal].mean()),
        "helps_nonvocal_mean": float(mean[~vocal].mean()),
        "frac_retain_helps": float((mean > 0).mean()),
    }


def plot(path: Path, song: str, vocal_db: np.ndarray, vocal: np.ndarray,
         grads: np.ndarray) -> None:
    """Vocal activity vs. mean 'retain helps' signal and its two halves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(vocal)) / FRAME_RATE
    helps = -grads
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
    axes[0].plot(t, vocal_db, color="gray", lw=0.8)
    axes[0].fill_between(t, -60, 0, where=vocal, color="tab:orange", alpha=0.3,
                         label="vocal frames")
    axes[0].set_ylim(-60, 2)
    axes[0].set_ylabel("vocal dB")
    axes[0].legend(loc="lower right")
    axes[0].set_title(song)
    for start, label in ((0, "half A"), (1, "half B")):
        axes[1].plot(t, smooth(helps[start::2].mean(0)), lw=0.8, label=label)
    axes[1].plot(t, smooth(helps.mean(0)), color="black", lw=1.4, label="mean")
    axes[1].axhline(0, color="gray", lw=0.5)
    axes[1].fill_between(t, *axes[1].get_ylim(), where=vocal, color="tab:orange",
                         alpha=0.15)
    axes[1].set_ylabel("-dL/dg (retain helps)")
    axes[1].set_xlabel("seconds")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    """Select vocal+accompaniment clips, then probe lyrics-loss gradients on g."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    from demucs.pretrained import get_model

    separator = get_model("htdemucs").models[0].eval()
    handler = initialize_handler(args.device)
    decoder = handler.model.decoder.eval().requires_grad_(False)
    vae = handler.vae.eval().requires_grad_(False)
    dtype = next(decoder.parameters()).dtype
    transcripts = {p["song"]: p["transcript_a"] for p in
                   json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]}
    splits = set(args.splits.split(","))
    records = [r for r in json.loads(args.index.read_text(encoding="utf-8"))
               if r["split"] in splits]

    # 1. Clip selection: needs both sung and accompaniment-only stretches.
    candidates = []
    for record in records:
        cached = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
        frames = cached["source"].shape[1]
        with torch.no_grad():
            stereo = vae.decode(cached["source"].to(device, next(vae.parameters()).dtype)
                                .transpose(1, 2)).sample[0].float().cpu()
        vocal, vocal_db = vocal_mask(separator, stereo, frames, args.vocal_db)
        words = len(transcripts.get(record["song"], "").split())
        info = {"song": record["song"], "split": record["split"],
                "vocal_frac": float(vocal.mean()),
                "longest_accompaniment_s": longest_run(~vocal) / FRAME_RATE,
                "words": words}
        info["eligible"] = bool(
            args.min_vocal_frac <= info["vocal_frac"] <= args.max_vocal_frac
            and info["longest_accompaniment_s"] >= args.min_gap_seconds
            and words >= args.min_words)
        candidates.append((info, record, vocal, vocal_db))
        print(json.dumps(info, ensure_ascii=False), flush=True)
    eligible = sorted((c for c in candidates if c[0]["eligible"]),
                      key=lambda c: abs(c[0]["vocal_frac"] - 0.5))[: args.songs]
    (args.output_dir / "clip_selection.json").write_text(json.dumps(
        {"criteria": {k: getattr(args, k) for k in ("vocal_db", "min_vocal_frac",
                                                    "max_vocal_frac", "min_gap_seconds",
                                                    "min_words")},
         "candidates": [c[0] for c in candidates],
         "selected": [c[0]["song"] for c in eligible]}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    del separator
    if not eligible:
        raise SystemExit("no clip has both vocals and accompaniment under these criteria")

    # 2. Gradient probe on the selected clips.
    asr = LyricsAsrLoss(args.asr_model, device)
    results = []
    for number, (info, record, vocal, vocal_db) in enumerate(eligible):
        cached = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
        frames = cached["source"].shape[1]
        pair = {k: v.to(device) for k, v in crop(cached, 0, frames, dtype).items()}
        prepared = asr.prepare(transcripts[record["song"]], frames / FRAME_RATE)
        with torch.no_grad():
            src_wave = decode(vae, pair["source"])
            parity = asr.mel_parity(src_wave)
            source_loss = asr.loss(src_wave, prepared).item()
        grads, losses, timings = [], [], []
        for seed_index in range(args.noise_seeds):
            generator = torch.Generator(device="cpu").manual_seed(
                args.seed + 1000 * number + seed_index)
            noise = torch.randn(pair["source"].shape, generator=generator).to(device, dtype)
            logits = torch.full((frames,), math.log(args.budget / (1 - args.budget)),
                                device=device, requires_grad=True)
            tic = time.time()
            output = rollout(decoder, pair, torch.sigmoid(logits), noise,
                             args.retain_timestep, args.checkpoint)
            loss = asr.loss(decode(vae, output), prepared)
            loss.backward()
            timings.append(time.time() - tic)
            grads.append(logits.grad.detach().float().cpu().numpy())
            losses.append(loss.item())
            del output, loss, logits
        grads = np.stack(grads)
        entry = {**info, "source_lyrics_loss": source_loss,
                 "uniform_lyrics_loss_mean": float(np.mean(losses)),
                 "uniform_lyrics_loss_std": float(np.std(losses)),
                 "mel_parity_max_abs": parity, "seconds_per_seed": float(np.mean(timings)),
                 "peak_mem_gb": (torch.cuda.max_memory_allocated() / 2**30
                                 if device.type == "cuda" else None),
                 **gradient_summary(grads, vocal)}
        results.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        np.save(args.output_dir / f"{record['song']}_grads.npy", grads)
        np.save(args.output_dir / f"{record['song']}_vocal.npy", vocal)
        plot(args.output_dir / f"{record['song']}.png", record["song"], vocal_db, vocal, grads)
        del pair
    report = {"args": {k: str(v) for k, v in vars(args).items()}, "results": results}
    (args.output_dir / "lyrics_probe_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
