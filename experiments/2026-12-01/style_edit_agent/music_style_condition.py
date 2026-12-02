"""Whole-recording MERT features and audio-only style tokens for ACE.

This is a replacement prototype, not a validated disentangled style encoder.
The frozen music model supplies features; the trainable resampler has no text
input. Target style captions must be absent in the main experiment.
"""

from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn


def recording_windows(frame_count, sample_rate, seconds=5.0, excluded=()):
    """Cover the recording, including its tail, except explicit target intervals.

    Each window is encoded separately to bound MERT attention memory. Chunking
    is not truncation: every nonexcluded sample belongs to exactly one window.
    """
    if frame_count <= 0 or sample_rate <= 0 or seconds <= 0:
        raise ValueError("Audio length, sample rate and window duration must be positive")
    blocked = []
    for start, end in excluded:
        if start < 0 or end <= start:
            raise ValueError("Invalid excluded time interval")
        left = min(frame_count, round(start * sample_rate))
        right = min(frame_count, round(end * sample_rate))
        if right > left:
            blocked.append((left, right))
    merged = []
    for left, right in sorted(blocked):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    allowed, cursor = [], 0
    for left, right in merged:
        if cursor < left:
            allowed.append((cursor, left))
        cursor = right
    if cursor < frame_count:
        allowed.append((cursor, frame_count))
    width = max(1, round(seconds * sample_rate))
    return [(start, min(start + width, right))
            for left, right in allowed for start in range(left, right, width)]


def encode_recording(audio_path, model_dir, output_path, device="cpu", excluded=(), seconds=5.0):
    """Cache every eligible segment's mean/std at all thirteen MERT states.

    Means and standard deviations are computed over valid audio frames only.
    The final short window is padded for convolution, then its padding is masked.
    Raw VAE latents and target text do not enter this feature cache.
    """
    import librosa
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    audio_path, model_dir, output_path = map(Path, (audio_path, model_dir, output_path))
    verification = json.loads((model_dir / "verified_download.json").read_text())
    for name, record in verification["files"].items():
        file = model_dir / name
        if (not file.is_file() or file.stat().st_size != record["bytes"]
                or hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"]):
            raise ValueError(f"Unverified MERT model file: {name}")
    if output_path.exists():
        raise FileExistsError("Keep existing feature caches; use a new output path")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True,
                                     local_files_only=True).to(device).eval().requires_grad_(False)
    waveform, sample_rate = librosa.load(audio_path, sr=processor.sampling_rate, mono=True)
    windows = recording_windows(len(waveform), sample_rate, seconds, excluded)
    if not windows:
        raise ValueError("No reference audio remains after excluding target intervals")
    features = []
    with torch.inference_mode():
        for index, (left, right) in enumerate(windows):
            audio = waveform[left:right]
            # Normalize the genuine samples before adding zero padding.
            processed = processor(audio, sampling_rate=sample_rate, return_tensors="pt")
            values = processed.input_values
            minimum = sample_rate  # safe minimum for the convolutional front end
            if values.shape[-1] < minimum:
                values = torch.nn.functional.pad(values, (0, minimum - values.shape[-1]))
            states = model(values.to(device), output_hidden_states=True).hidden_states
            valid = max(1, int(model._get_feat_extract_output_lengths(torch.tensor(len(audio)))))
            summaries = []
            for state in states:
                frames = state[0, :valid].float()
                summaries.append(torch.cat([frames.mean(0), frames.std(0, unbiased=False)]))
            features.append(torch.stack(summaries).cpu())
            print(json.dumps({"audio": audio_path.name, "segment": index + 1,
                              "segments": len(windows), "start": left / sample_rate,
                              "end": right / sample_rate}), flush=True)
    features = torch.stack(features)
    if not torch.isfinite(features).all():
        raise RuntimeError("Nonfinite MERT features")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"segment_features": features,
                "segment_durations": torch.tensor([(r - l) / sample_rate for l, r in windows])},
               output_path)
    metadata = {"encoder": "m-a-p/MERT-v1-95M", "revision": verification["revision"],
                "audio": str(audio_path), "audio_sha256": hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                "sample_rate": sample_rate, "recording_seconds": len(waveform) / sample_rate,
                "processed_seconds": sum(r - l for l, r in windows) / sample_rate,
                "excluded_seconds": [list(interval) for interval in excluded],
                "windows_seconds": [[l / sample_rate, r / sample_rate] for l, r in windows],
                "features_shape": list(features.shape), "requires_target_style_text": False,
                "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
                "musical_effectiveness": "not_evaluated"}
    output_path.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


class StyleResamplerBlock(nn.Module):
    """Queries attend to all audio segments, interact, then pass through an FFN."""

    def __init__(self, width, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.memory_norm = nn.LayerNorm(width)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))

    def forward(self, queries, memory, padding_mask):
        queries = queries + self.cross_attention(self.query_norm(queries),
                    self.memory_norm(memory), self.memory_norm(memory),
                    key_padding_mask=padding_mask, need_weights=False)[0]
        normalized = self.self_norm(queries)
        queries = queries + self.self_attention(normalized, normalized, normalized,
                                                need_weights=False)[0]
        return queries + self.ff(self.ff_norm(queries))


class MusicStyleConditioner(nn.Module):
    """Frozen MERT segment features -> eight trainable 2048-D audio conditions.

    This Transformer resampler replaces style-caption conditioning; it never
    concatenates text features or produces a shared additive caption bias.
    """

    def __init__(self, feature_dim=1536, num_mert_states=13, width=256,
                 heads=8, depth=2, num_tokens=8, output_dim=2048):
        super().__init__()
        self.config = dict(feature_dim=feature_dim, num_mert_states=num_mert_states,
                           width=width, heads=heads, depth=depth,
                           num_tokens=num_tokens, output_dim=output_dim)
        self.layer_weights = nn.Parameter(torch.zeros(num_mert_states))
        self.input_projection = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, width))
        self.queries = nn.Parameter(torch.randn(num_tokens, width) / math.sqrt(width))
        self.blocks = nn.ModuleList([StyleResamplerBlock(width, heads) for _ in range(depth)])
        self.output_projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output_dim))

    def forward(self, segment_features, segment_mask=None):
        if segment_features.ndim != 4:
            raise ValueError("Expected [batch, segments, MERT states, feature dimension]")
        if segment_features.shape[-2:] != (self.config["num_mert_states"], self.config["feature_dim"]):
            raise ValueError("MERT feature shape differs from model configuration")
        if segment_mask is None:
            segment_mask = torch.ones(segment_features.shape[:2], dtype=torch.bool,
                                      device=segment_features.device)
        if segment_mask.shape != segment_features.shape[:2] or not segment_mask.bool().any(1).all():
            raise ValueError("Every recording must have at least one valid audio segment")
        mixed = torch.einsum("bslf,l->bsf", segment_features, self.layer_weights.softmax(0))
        memory = self.input_projection(mixed)
        queries = self.queries[None].expand(memory.shape[0], -1, -1)
        for block in self.blocks:
            queries = block(queries, memory, ~segment_mask.bool())
        return self.output_projection(queries)


class TextStyleConditioner(nn.Module):
    """Matched query adapter for detailed ACE text encoder features.

    Pad 1024-D text features to the same 1536-D input width as audio. The
    resampler has the same depth, width and eight output tokens. Only twelve
    layer-mixing scalars differ because text has one feature source.
    """

    def __init__(self, text_dim=1024, feature_dim=1536, width=256, heads=8,
                 depth=2, num_tokens=8, output_dim=2048):
        super().__init__()
        self.config = dict(text_dim=text_dim, feature_dim=feature_dim, width=width,
                           heads=heads, depth=depth, num_tokens=num_tokens,
                           output_dim=output_dim)
        if text_dim > feature_dim:
            raise ValueError("Text features must fit the common adapter input width")
        self.resampler = MusicStyleConditioner(feature_dim, 1, width, heads,
                                               depth, num_tokens, output_dim)

    def forward(self, text_features, text_mask=None):
        if text_features.ndim != 3 or text_features.shape[-1] != self.config["text_dim"]:
            raise ValueError("Expected detailed text [batch, tokens, text dimension]")
        features = torch.nn.functional.pad(text_features,
                        (0, self.config["feature_dim"] - self.config["text_dim"]))
        return self.resampler(features.unsqueeze(2), text_mask)


class FrozenMertConditioner(nn.Module):
    """Preserve an independently selected MERT vector for an ACE-reading probe.

    Training changes ACE LoRA only. Fixed training-split normalization, vector
    normalization and zero padding contain no trainable compression or queries.
    This one-token diagnostic is not a final fine-grained style architecture.
    """

    def __init__(self, layer=7, feature_dim=1536, output_dim=2048, rms=0.6):
        super().__init__()
        self.config = dict(layer=layer, feature_dim=feature_dim, output_dim=output_dim, rms=rms)
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))

    def forward(self, segment_features, segment_mask=None):
        if segment_features.ndim != 4:
            raise ValueError("Expected cached MERT [batch, windows, layers, features]")
        if segment_mask is None:
            segment_mask = torch.ones(segment_features.shape[:2], device=segment_features.device, dtype=torch.bool)
        weights = segment_mask.float() / segment_mask.sum(1, keepdim=True).clamp_min(1)
        features = torch.einsum("bs,bsf->bf", weights, segment_features[:,:,self.config["layer"]])
        standardized = (features-self.mean) / self.scale.clamp_min(1e-5)
        fixed = torch.nn.functional.normalize(standardized,dim=-1)
        fixed = torch.nn.functional.pad(fixed, (0,self.config["output_dim"]-self.config["feature_dim"]))
        return (fixed * self.config["rms"] * math.sqrt(self.config["output_dim"]))[:,None]


def replace_style_caption(encoder_states, encoder_mask, caption_mask, style_tokens):
    """Remove a known caption-condition span and pack new audio tokens instead.

    Only positions explicitly selected by caption_mask are removed. Current
    callers encode an empty style caption and pass an all-zero caption_mask,
    preserving all valid neutral instruction, metadata, lyric and timbre states.
    New style tokens are appended to that shared decoder attention memory.
    Compare against a neutral-caption control and the ordinary text baseline.
    """
    if encoder_mask.shape != encoder_states.shape[:2] or caption_mask.shape != encoder_mask.shape:
        raise ValueError("Condition masks have unexpected shapes")
    if style_tokens.ndim != 3 or (style_tokens.shape[0], style_tokens.shape[-1]) != (
            encoder_states.shape[0], encoder_states.shape[-1]):
        raise ValueError("Audio style tokens differ in batch size or hidden dimension")
    kept = encoder_mask.bool() & ~caption_mask.bool()
    states = torch.cat([encoder_states, style_tokens.to(encoder_states)], dim=1)
    mask = torch.cat([kept, torch.ones(style_tokens.shape[:2], dtype=torch.bool,
                                     device=kept.device)], dim=1)
    order = mask.to(torch.int64).argsort(dim=1, descending=True, stable=True)
    states = states.gather(1, order[..., None].expand_as(states))
    mask = mask.gather(1, order)
    # Masked caption states are discarded, not merely marked as padding.
    states = states.masked_fill(~mask[..., None], 0)
    return states, mask


@contextmanager
def music_style_encoder_hook(model, conditioner, features, *, neutral_caption,
                             segment_mask=None):
    """Attach audio tokens to ACE with an explicitly empty target-style caption.

    The caller must also pass caption="" to generation/preprocessing. ACE still
    embeds its neutral instruction and metadata; these controls are preserved.
    New audio tokens replace the *source of style information*, not all text.
    """
    if neutral_caption != "":
        raise ValueError("Audio-only style replacement requires an empty style caption")
    parameter = next(conditioner.parameters(), None)
    if parameter is None:
        parameter = next(conditioner.buffers())
    features = features.to(parameter)
    if segment_mask is not None:
        segment_mask = segment_mask.to(parameter.device)

    def replace(module, args, kwargs, output):
        states, mask = output
        tokens = conditioner(features, segment_mask)
        # Neutral text contains control instructions/metadata, not target style.
        return replace_style_caption(states, mask, torch.zeros_like(mask), tokens)

    after = model.encoder.register_forward_hook(replace, with_kwargs=True)
    try:
        yield
    finally:
        after.remove()
