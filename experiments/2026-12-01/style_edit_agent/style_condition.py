"""Learn a compact reference-and-text residual for ACE's existing text conditions."""

from contextlib import contextmanager

import torch
from torch import nn


class StyleConditionEncoder(nn.Module):
    """Pool reference latents into unordered summaries and condition on target text.

    This bottleneck is a hypothesis for style conditioning, not a guarantee of
    separating style from lyrics or melody. The final projection starts at zero.
    """

    def __init__(self, latent_dim=64, text_dim=1024, output_dim=2048,
                 bottleneck_dim=128, num_queries=4, reference_delta=False):
        super().__init__()
        self.config = dict(latent_dim=latent_dim, text_dim=text_dim,
                           output_dim=output_dim, bottleneck_dim=bottleneck_dim,
                           num_queries=num_queries, reference_delta=reference_delta)
        self.reference_delta = reference_delta
        self.reference = nn.Sequential(nn.LayerNorm(latent_dim),
                                       nn.Linear(latent_dim, bottleneck_dim), nn.SiLU())
        self.queries = nn.Parameter(torch.randn(num_queries, bottleneck_dim) * 0.02)
        self.fusion = nn.Sequential(
            nn.LayerNorm(num_queries * bottleneck_dim + text_dim),
            nn.Linear(num_queries * bottleneck_dim + text_dim, bottleneck_dim),
            nn.SiLU(), nn.LayerNorm(bottleneck_dim))
        self.output = nn.Linear(bottleneck_dim, output_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def encode(self, reference_latents, target_text, reference_mask=None):
        """Return a compact code with no explicit reference temporal coordinates."""
        if reference_latents.ndim != 3 or target_text.ndim != 2:
            raise ValueError("Expected reference [batch,time,channels] and text [batch,channels]")
        if reference_latents.shape[0] != target_text.shape[0]:
            raise ValueError("Reference and text batch sizes differ")
        features = self.reference(reference_latents)
        scores = torch.einsum("qd,btd->bqt", self.queries, features)
        scores = scores / features.shape[-1] ** 0.5
        if reference_mask is not None:
            if reference_mask.shape != reference_latents.shape[:2]:
                raise ValueError("Reference mask shape differs from reference sequence")
            if not reference_mask.bool().any(dim=1).all():
                raise ValueError("Every reference must contain at least one valid frame")
            scores = scores.masked_fill(~reference_mask[:, None].bool(), float("-inf"))
        pooled = torch.einsum("bqt,btd->bqd", scores.softmax(dim=-1), features)
        return self.fusion(torch.cat([pooled.flatten(1), target_text], dim=-1))

    def forward(self, reference_latents, target_text, reference_mask=None, strength=1.0):
        """Return a residual; strength zero leaves the baseline exactly unchanged."""
        code = self.encode(reference_latents, target_text, reference_mask)
        if self.reference_delta:
            empty = self.encode(torch.zeros_like(reference_latents), target_text, reference_mask)
            # Remove the text-only and constant-reference paths. Normalization
            # gives the observed reference difference a useful training scale.
            difference = torch.nn.functional.normalize(code - empty, dim=-1, eps=1e-6)
            return torch.nn.functional.linear(difference, self.output.weight) * strength
        return self.output(code) * strength


def apply_style_condition(encoder_states, text_token_mask, style_residual):
    """Add the residual only at valid caption positions, preserving other tokens."""
    if text_token_mask.shape != encoder_states.shape[:2]:
        raise ValueError("Caption token mask has an unexpected shape")
    return encoder_states + text_token_mask[..., None].to(encoder_states) * style_residual[:, None]


@contextmanager
def style_projector_hook(model, module, reference_latents, strength=1.0):
    """Use the same residual at ACE's caption projector during real generation."""
    reference_latents = reference_latents.to(next(module.parameters()))

    def inject(projector, args, projected):
        text = args[0].mean(dim=1).to(next(module.parameters()))
        residual = module(reference_latents, text, strength=strength).to(projected)
        return projected + residual[:, None]

    hook = model.encoder.text_projector.register_forward_hook(inject)
    try:
        yield
    finally:
        hook.remove()
