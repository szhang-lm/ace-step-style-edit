"""What does source retention actually preserve: word identity, or word timing?

ACE-Step's cover task feeds the lyrics text and the source's 25 Hz semantic hints
to the DiT at every denoising step, independently of any retention gate.  So word
*identity* may survive even with zero retention, and the quantity a retention gate
can still change is *when* each word is sung.

For each clip this measures, as a function of a uniform gate g:

* ``ctc_loss``      -- CTC score of the known lyrics (word identity)
* ``onset_median``  -- median |word onset - source word onset| in seconds (timing)
* ``onset_bad``     -- fraction of words more than ``--tolerance`` off

Word onsets come from CTC forced alignment of the same transcript on the source and
on each output, so a clip whose source alignment is already unreliable (high CER) is
reported with ``alignment_ok: false`` and excluded from the summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torchaudio

from experiments.lyrics_ctc_loss import VocalCtcLoss, character_error_rate
from experiments.probe_start_gate_feasibility import crop, initialize_handler, rollout

FRAME_RATE = 25
VAE_RATE = 48000


def parse_args() -> argparse.Namespace:
    """Read data, device, gate values and selection thresholds."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--splits", default="validation,test")
    parser.add_argument("--songs", type=int, default=8)
    parser.add_argument("--gates", default="0,0.078,0.2,0.4")
    parser.add_argument("--noise-seeds", type=int, default=3)
    parser.add_argument("--retain-timestep", type=float, default=0.375)
    parser.add_argument("--tolerance", type=float, default=0.5)
    parser.add_argument("--max-source-cer", type=float, default=0.6,
                        help="clips whose source CER exceeds this are not summarized")
    parser.add_argument("--min-words", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261205)
    return parser.parse_args()


def decode_stereo(vae: torch.nn.Module, latent: torch.Tensor) -> torch.Tensor:
    """VAE-decode [1, T, C] latents to a [2, N] 48 kHz waveform."""
    dtype = next(vae.parameters()).dtype
    return vae.decode(latent.transpose(1, 2).to(dtype)).sample[0].float()


def word_onsets(ctc: VocalCtcLoss, wave48: torch.Tensor,
                target: torch.Tensor) -> np.ndarray:
    """Forced-align ``target`` to the audio; return each word's onset in seconds."""
    log_probs = ctc.log_probs(wave48).cpu()[None]
    path, _ = torchaudio.functional.forced_align(log_probs, target[None].cpu(),
                                                 blank=ctc.blank)
    rate = log_probs.shape[1] / (wave48.shape[-1] / VAE_RATE)
    onset: dict[int, float] = {}
    position, previous = 0, -1
    for frame, token in enumerate(path[0].tolist()):
        if token != previous and token != ctc.blank:
            onset.setdefault(position, frame / rate)
            position += 1
        previous = token
    space = ctc.label_to_id["|"]
    starts, new_word = [], True
    for index, token in enumerate(target.tolist()):
        if token == space:
            new_word = True
        elif new_word:
            starts.append(onset.get(index, np.nan))
            new_word = False
    return np.array(starts)


def main() -> None:
    """Sweep a uniform gate and report identity vs. timing preservation."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    handler = initialize_handler(args.device)
    decoder = handler.model.decoder.eval().requires_grad_(False)
    vae = handler.vae.eval().requires_grad_(False)
    dtype = next(decoder.parameters()).dtype
    ctc = VocalCtcLoss(device)
    transcripts = {p["song"]: p["transcript_a"] for p in
                   json.loads(args.manifest.read_text(encoding="utf-8"))["pairs"]}
    splits = set(args.splits.split(","))
    records = [r for r in json.loads(args.index.read_text(encoding="utf-8"))
               if r["split"] in splits and
               len(transcripts.get(r["song"], "").split()) >= args.min_words][: args.songs]
    gates = [float(v) for v in args.gates.split(",")]
    results = []
    for number, record in enumerate(records):
        cached = torch.load(str(record["cache"]), map_location="cpu", weights_only=True)
        frames = cached["source"].shape[1]
        pair = {k: v.to(device) for k, v in crop(cached, 0, frames, dtype).items()}
        target = ctc.encode(transcripts[record["song"]])
        with torch.no_grad():
            source = decode_stereo(vae, pair["source"])
            source_cer = character_error_rate(transcripts[record["song"]],
                                              ctc.transcribe(source))
            reference = word_onsets(ctc, source, target)
            entry = {"song": record["song"], "split": record["split"],
                     "words": int(len(reference)), "source_cer": source_cer,
                     "source_ctc_loss": ctc.loss(source, target).item(),
                     "alignment_ok": bool(source_cer <= args.max_source_cer), "arms": {}}
            for gate_value in gates:
                losses, deviations = [], []
                for seed_index in range(args.noise_seeds):
                    generator = torch.Generator(device="cpu").manual_seed(
                        args.seed + 1000 * number + seed_index)
                    noise = torch.randn(pair["source"].shape,
                                        generator=generator).to(device, dtype)
                    gate = torch.full((frames,), gate_value, device=device)
                    wave = decode_stereo(vae, rollout(decoder, pair, gate, noise,
                                                      args.retain_timestep, False))
                    losses.append(ctc.loss(wave, target).item())
                    deviations.append(np.abs(word_onsets(ctc, wave, target) - reference))
                stacked = np.concatenate(deviations)
                entry["arms"][str(gate_value)] = {
                    "ctc_loss_mean": float(np.mean(losses)),
                    "ctc_loss_std": float(np.std(losses)),
                    "onset_median": float(np.nanmedian(stacked)),
                    "onset_bad": float(np.nanmean(stacked > args.tolerance)),
                }
        results.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        del pair
    usable = [e for e in results if e["alignment_ok"]]
    summary = {str(g): {
        "onset_median": float(np.mean([e["arms"][str(g)]["onset_median"] for e in usable])),
        "onset_bad": float(np.mean([e["arms"][str(g)]["onset_bad"] for e in usable])),
        "ctc_loss": float(np.mean([e["arms"][str(g)]["ctc_loss_mean"] for e in usable])),
    } for g in gates} if usable else {}
    report = {"args": {k: str(v) for k, v in vars(args).items()},
              "usable_clips": [e["song"] for e in usable],
              "summary_over_usable": summary, "results": results}
    (args.output_dir / "retention_timing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
