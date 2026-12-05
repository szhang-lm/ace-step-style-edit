"""Differentiable lyrics loss via vocal separation + CTC (no autoregressive text prior).

Teacher-forced cross-entropy on an autoregressive ASR lets the language model
predict the lyrics from the text prefix alone, so the loss depends only weakly on
the audio.  CTC has no text prior: it scores P(lyrics | audio) from frame-wise
acoustic posteriors only, and those posteriors are themselves time-aligned, so the
same model also says *where* the lyrics survived.

A speech-trained CTC model cannot read a full mix (CER around 0.8 on Covers80
clips), so the chain separates vocals first:

    48 kHz stereo -> HTDemucs vocals -> 16 kHz -> wav2vec2 CTC -> log P(lyrics)

Every stage is a torch op, so the gradient reaches whatever produced the waveform.
Both frozen models are speech/music models used only as measurement; absolute CER
on singing stays high, so use the loss for comparisons between arms, not as an
absolute transcription score.
"""

from __future__ import annotations

import re

import torch
import torch.nn.functional as F
import torchaudio

W2V_RATE = 16000
VAE_RATE = 48000


class VocalCtcLoss:
    """CTC score of known lyrics, measured on the separated vocal stem."""

    def __init__(self, device: torch.device) -> None:
        """Load frozen HTDemucs and wav2vec2-CTC."""
        from demucs.pretrained import get_model

        self.device = device
        self.separator = get_model("htdemucs").models[0].to(device).eval()
        self.separator.requires_grad_(False)
        self.vocal_index = self.separator.sources.index("vocals")
        self.demucs_rate = self.separator.samplerate
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.w2v = bundle.get_model().to(device).eval().requires_grad_(False)
        self.w2v_normalize = bundle._normalize_waveform
        self.labels = bundle.get_labels()
        self.blank = self.labels.index("-")
        self.label_to_id = {label: index for index, label in enumerate(self.labels)}
        # HTDemucs' transformer is built for exactly this many samples per call.
        self.segment = int(self.separator.segment * self.demucs_rate)

    def encode(self, text: str) -> torch.Tensor:
        """Map text to wav2vec2 character ids ('|' for space); unknown chars dropped."""
        cleaned = re.sub(r"\s+", "|", re.sub(r"[^A-Z' ]", "", text.upper()).strip())
        ids = [self.label_to_id[c] for c in cleaned if c in self.label_to_id]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def vocals(self, wave48: torch.Tensor) -> torch.Tensor:
        """Separate vocals from a [2, N] 48 kHz waveform; returns mono 16 kHz."""
        mix = torchaudio.functional.resample(wave48, VAE_RATE, self.demucs_rate)
        mean = mix.mean(dim=(0, 1), keepdim=True)
        std = mix.std(dim=(0, 1), keepdim=True).clamp_min(1e-5)
        chunks = []
        for start in range(0, mix.shape[-1], self.segment):
            piece = mix[..., start:start + self.segment]
            kept = piece.shape[-1]
            if kept < self.demucs_rate // 10:
                continue
            if kept < self.segment:
                piece = F.pad(piece, (0, self.segment - kept))
            stems = self.separator(((piece - mean) / std)[None])[0]
            chunks.append((stems[self.vocal_index] * std + mean)[..., :kept])
        vocals = torch.cat(chunks, dim=-1).mean(dim=0)
        return torchaudio.functional.resample(vocals, self.demucs_rate, W2V_RATE)

    def log_probs(self, wave48: torch.Tensor) -> torch.Tensor:
        """Frame-wise CTC log-posteriors [frames, 29] at about 50 Hz."""
        vocals = self.vocals(wave48.float())
        peak = vocals.abs().max().clamp_min(1e-6)
        wave = (vocals / peak * 0.5)[None]
        if self.w2v_normalize:
            wave = F.layer_norm(wave, wave.shape)
        logits, _ = self.w2v(wave)
        return F.log_softmax(logits[0].float(), dim=-1)

    def loss(self, wave48: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mean per-target-character CTC loss of ``target`` given the audio.

        The CTC op runs on CPU: MPS does not implement ``aten::_ctc_loss`` and the
        posterior grid is only a few thousand floats, so the transfer is cheap and
        autograd carries the gradient back to ``wave48``.
        """
        log_probs = self.log_probs(wave48).cpu()
        return F.ctc_loss(
            log_probs[:, None], target[None].cpu(),
            torch.tensor([log_probs.shape[0]]), torch.tensor([target.shape[0]]),
            blank=self.blank, reduction="mean", zero_infinity=True)

    @torch.no_grad()
    def transcribe(self, wave48: torch.Tensor) -> str:
        """Greedy CTC decode, for reporting character error rate."""
        ids = self.log_probs(wave48).argmax(dim=-1).tolist()
        out, previous = [], -1
        for index in ids:
            if index != previous and index != self.blank:
                out.append(self.labels[index])
            previous = index
        return "".join(out).replace("|", " ").strip()

    @torch.no_grad()
    def speech_evidence(self, wave48: torch.Tensor, frames: int) -> torch.Tensor:
        """Per-latent-frame probability that something is being sung [frames]."""
        probs = self.log_probs(wave48).exp()
        speech = 1.0 - probs[:, self.blank]
        return F.interpolate(speech[None, None], size=frames, mode="linear",
                             align_corners=False)[0, 0]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance over characters, normalized by reference length."""
    def clean(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^A-Z' ]", "", text.upper())).strip()

    reference, hypothesis = clean(reference), clean(hypothesis)
    previous = list(range(len(hypothesis) + 1))
    for i, r in enumerate(reference, 1):
        current = [i]
        for j, h in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / max(1, len(reference))
