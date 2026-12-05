"""Differentiable lyrics loss: frozen Qwen3-ASR scores how well audio "says" known lyrics.

The ASR is teacher-forced with the source transcript, and the loss is the mean
cross-entropy of the transcript tokens.  Every step from the 48 kHz waveform to
the loss is a torch op (resample -> Whisper log-mel -> audio encoder -> LLM), so
the gradient reaches whatever produced the waveform.  The log-mel reproduces
transformers' WhisperFeatureExtractor (checked by ``mel_parity``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

ASR_RATE = 16000


class LyricsAsrLoss:
    """Teacher-forced Qwen3-ASR cross-entropy of a fixed transcript."""

    def __init__(self, model_dir: Path, device: torch.device,
                 dtype: torch.dtype = torch.bfloat16, language: str = "English") -> None:
        """Load the frozen ASR and its processor."""
        import qwen_asr  # noqa: F401  (registers the Qwen3-ASR auto classes)
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.dtype = dtype
        self.language = language
        self.processor = AutoProcessor.from_pretrained(str(model_dir), fix_mistral_regex=True)
        model = AutoModel.from_pretrained(str(model_dir), dtype=dtype)
        self.thinker = model.thinker.to(device).eval().requires_grad_(False)
        extractor = self.processor.feature_extractor
        self.n_fft = extractor.n_fft
        self.hop = extractor.hop_length
        self.mel_filters = torch.from_numpy(np.asarray(extractor.mel_filters)).float().to(device)
        self.window = torch.hann_window(self.n_fft, device=device)

    def _prompt(self) -> str:
        """Chat prompt that forces text-only output in the given language."""
        messages = [{"role": "system", "content": ""},
                    {"role": "user", "content": [{"type": "audio", "audio": ""}]}]
        base = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                                                  tokenize=False)
        return base + f"language {self.language}<asr_text>"

    def prepare(self, transcript: str, seconds: float) -> dict[str, torch.Tensor]:
        """Token ids, masks and the transcript-token label mask for one clip length."""
        dummy = [np.zeros(int(round(seconds * ASR_RATE)), dtype=np.float32)]
        prefix = self.processor(text=[self._prompt()], audio=dummy, return_tensors="pt")
        full = self.processor(text=[self._prompt() + transcript.strip() + "<|im_end|>"],
                              audio=dummy, return_tensors="pt")
        ids = full["input_ids"]
        labels = ids.clone()
        labels[:, : prefix["input_ids"].shape[1]] = -100
        return {"input_ids": ids.to(self.device),
                "attention_mask": full["attention_mask"].to(self.device),
                "feature_attention_mask": full["feature_attention_mask"].to(self.device),
                "labels": labels.to(self.device),
                "frames": int(full["input_features"].shape[-1])}

    def log_mel(self, wave16: torch.Tensor, frames: int) -> torch.Tensor:
        """Whisper log-mel [1, 128, frames] of a mono 16 kHz waveform (differentiable)."""
        spec = torch.stft(wave16, self.n_fft, self.hop, window=self.window,
                          return_complex=True)
        power = spec[..., :-1].abs().square()
        mel = self.mel_filters.T @ power
        log = mel.clamp_min(1e-10).log10()
        log = torch.maximum(log, log.max() - 8.0)
        log = (log + 4.0) / 4.0
        if log.shape[-1] < frames:
            log = F.pad(log, (0, frames - log.shape[-1]))
        return log[None, :, :frames]

    def to_16k(self, wave48: torch.Tensor) -> torch.Tensor:
        """Resample a mono 48 kHz waveform to 16 kHz (differentiable)."""
        return torchaudio.functional.resample(wave48, 48000, ASR_RATE)

    def loss(self, wave48: torch.Tensor, prepared: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean cross-entropy of the transcript tokens given the audio."""
        features = self.log_mel(self.to_16k(wave48.float()), prepared["frames"])
        out = self.thinker(
            input_ids=prepared["input_ids"],
            attention_mask=prepared["attention_mask"],
            input_features=features.to(self.dtype),
            feature_attention_mask=prepared["feature_attention_mask"],
        )
        logits = out.logits[:, :-1].float()
        target = prepared["labels"][:, 1:]
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1),
                               ignore_index=-100)

    @torch.no_grad()
    def mel_parity(self, wave48: torch.Tensor) -> float:
        """Max |torch log-mel - WhisperFeatureExtractor| on one waveform."""
        wave16 = self.to_16k(wave48.float())
        reference = self.processor.feature_extractor(
            wave16.cpu().numpy(), sampling_rate=ASR_RATE, return_tensors="pt",
            padding="longest")["input_features"].to(self.device)
        ours = self.log_mel(wave16, reference.shape[-1])
        return float((ours - reference).abs().max())
