"""Inference-only Differential Diffusion adapter for ACE flow-matching latents."""

import hashlib
from pathlib import Path

import numpy as np
import torch

FRAME_METHODS = {"dd_threshold", "dd_uniform_budget", "historical_init",
                 "dual_path", "dual_uniform_budget",
                 "dual_inverse", "dual_inverse_uniform"}
DUAL_METHODS = {"dual_path", "dual_uniform_budget",
                "dual_inverse", "dual_inverse_uniform"}
UNIFORM_GATE_METHODS = {"dd_uniform_budget", "dual_uniform_budget",
                        "dual_inverse_uniform"}
INVERSE_DUAL_METHODS = {"dual_inverse", "dual_inverse_uniform"}


def array_hash(values):
    """Identify the exact map, including its shape and float32 values."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    return hashlib.sha256(str(values.shape).encode() + values.tobytes()).hexdigest()


def load_map(path, transform="identity", seed=20261126):
    """Load a temporal or time-channel map; shuffle only the time axis."""
    values = np.load(Path(path), allow_pickle=False).astype(np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not values.size:
        raise ValueError("Map must be nonempty [time] or [time, channels]")
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Map must be finite and in [0, 1]")
    if transform == "shuffle":
        values = values[np.random.default_rng(seed).permutation(len(values))]
    elif transform != "identity":
        raise ValueError("Unknown map transform")
    return np.ascontiguousarray(values)


class FrameEditor:
    """Apply fixed-coordinate source writes immediately before decoder evaluations."""

    def __init__(self, row):
        self.row = row
        expected_adapter = row.get("adapter_sha256")
        if expected_adapter and hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != expected_adapter:
            raise ValueError("Adapter changed since planning; create a new plan")
        self.values = load_map(row["map_path"], row.get("map_transform", "identity"),
                               row.get("map_seed", 20261126))
        if array_hash(self.values) != row["effective_map_sha256"]:
            raise ValueError("Map changed since planning")
        self.calls = []
        self.map = None
        self.last_gate = None

    def apply(self, state, source, noise, timestep):
        """Use ordinal i/N thresholds, but ACE's t*noise+(1-t)*source forward path."""
        index = len(self.calls)
        count = self.row["expected_nfe"]
        if not np.isfinite(timestep) or not 0 <= timestep <= 1:
            raise ValueError("Flow timestep must be finite and in [0, 1]")
        if index >= count or state.shape != source.shape or source.shape != noise.shape:
            raise ValueError("Invalid evaluation count or source/noise shape")
        if self.map is None:
            if self.values.shape[0] != state.shape[1] or self.values.shape[1] not in (
                    1, state.shape[2]):
                raise ValueError("Map length/channels must match actual source latents; no resizing")
            self.map = torch.from_numpy(self.values).to(state).unsqueeze(0)
        gate = torch.zeros_like(self.map)
        target_t = float(timestep)
        method = self.row["method"]
        if method == "historical_init":
            if index == 0:
                gate = self.map
                target_t = self.row["local_timestep"]
        elif index > 0:
            gate = (self.map > index / count).to(state.dtype)
            if method in UNIFORM_GATE_METHODS:
                gate = gate.float().mean().expand_as(gate)
        # Author SD2 initializes all positions from the original forward path on step zero.
        if index == 0 and method != "historical_init":
            result = timestep * noise + (1 - timestep) * source
            context_gate = torch.ones_like(self.map) if method in DUAL_METHODS else gate
        else:
            target = target_t * noise + (1 - target_t) * source
            if method in UNIFORM_GATE_METHODS:
                result = torch.lerp(state.float(), target.float(), gate.float()).to(state.dtype)
            else:
                result = torch.lerp(state, target, gate)
            if method in INVERSE_DUAL_METHODS:
                context_gate = 1 - gate
            elif method in DUAL_METHODS:
                context_gate = gate
            else:
                context_gate = torch.zeros_like(gate)
        self.last_gate = context_gate
        mean_gate = float(gate.float().mean())
        self.calls.append({"index": index, "t": float(timestep), "target_t": target_t,
                           "threshold": index / count, "gate_mean": mean_gate,
                           "context_gate_mean": float(context_gate.float().mean()),
                           "source_coefficient": mean_gate * (1 - target_t)})
        return result
