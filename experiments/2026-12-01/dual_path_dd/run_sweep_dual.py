"""Reuse ACE generation and its injection runtime, auditing executed conditions."""

import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys
from unittest.mock import patch

from sweep_plan import ACE, build_plan, parser


def tensor_hash(tensor):
    """Hash exact tensor bytes without converting bfloat16 to NumPy."""
    import torch
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(str((tuple(tensor.shape), tensor.dtype)).encode() + data).hexdigest()


def initialize(gpu):
    """Pin one authorized GPU and disable unrelated opt-in source controls."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for key in list(os.environ):
        if key.startswith("ACESTEP_VOCAL_") or key == "ACESTEP_DYNAMIC_NOISE_CONTROLLER":
            del os.environ[key]
    for key, value in {"HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2",
                       "MPLCONFIGDIR": "/tmp/native_sweep_matplotlib"}.items():
        os.environ.setdefault(key, value)
    sys.path.insert(0, str(ACE))
    import torch
    from experiments.paired_allocator_setup import initialize_handler
    torch.set_num_threads(2)
    handler = initialize_handler("cuda:0")
    runtime = inspect.getmodule(handler.model.generate_audio)
    if runtime is None or not hasattr(runtime, "load_dynamic_controller_from_env"):
        raise RuntimeError("Loaded ACE implementation has no audited injection runtime")
    handler.model.eval().requires_grad_(False)
    return handler, runtime


def generate_one(handler, runtime, row, output_dir):
    """Generate a single result and audit actual noise, source, context and NFE."""
    import torch
    import numpy as np
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler
    from experiments.generate_covers80_controller_arms import _load_controller
    from experiments.train_covers80_dynamic_controller import _ConstantController
    from frame_edit_dual import DUAL_METHODS, FRAME_METHODS, FrameEditor

    directory = output_dir / "jobs" / row["job_id"]
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if row.get("runner_sha256") and row["runner_sha256"] != runner_hash:
        raise RuntimeError("Runner changed since planning; use a new plan")
    if result_path.exists():
        saved = json.loads(result_path.read_text())
        if Path(saved["wav"]).is_file() and saved["job_id"] == row["job_id"]:
            runtime_hash = hashlib.sha256(Path(inspect.getfile(runtime)).read_bytes()).hexdigest()
            if saved["runtime_sha256"] != runtime_hash:
                raise RuntimeError("Runtime changed; use a new output directory")
            if saved.get("runner_sha256") != runner_hash:
                raise RuntimeError("Runner changed; use a new output directory")
            return saved
        raise RuntimeError(f"Existing result has missing audio: {result_path}")
    controller = None
    if row["method"] == "uniform":
        controller = _ConstantController(row["gate"])
    elif row["method"] == "learned":
        controller = _load_controller(Path(row["checkpoint"]), handler.device)
    controller_calls, decoder_calls, noise_audit, conditions = [], [], [], []
    editor = FrameEditor(row) if row["method"] in FRAME_METHODS else None
    captured = {}
    original_inject, original_noise = runtime.apply_dynamic_injection, handler.model.prepare_noise
    original_condition = handler.model.prepare_condition

    def tracked_condition(*args, **kwargs):
        """Fingerprint both source paths and distinguish Cover/non-Cover conditions."""
        result = original_condition(*args, **kwargs)
        if bool(kwargs["is_covers"].any()):
            captured["source"] = kwargs["src_latents"]
        conditions.append({"context_sha256": tensor_hash(result[2]),
                           "encoder_sha256": tensor_hash(result[0]),
                           "source_latent_sha256": tensor_hash(kwargs["src_latents"]),
                           "is_cover": bool(kwargs["is_covers"].any())})
        return result

    def tracked_inject(controller, current, source, noise, condition, timestep):
        """Record realized gate budget; preserve the runtime's original arithmetic."""
        if row["method"] == "learned":
            class Scaled(torch.nn.Module):
                def forward(self, *args):
                    return (controller(*args) * row["scale"]).clamp(0, 1)
            active = Scaled()
        else:
            active = controller
        result, gate = original_inject(active, current, source, noise, condition, timestep)
        controller_calls.append({"t": float(timestep), "gate_mean": float(gate.float().mean())})
        return result, gate

    def tracked_noise(context, seed=None):
        """Verify actual noise equality across methods rather than just equal seed labels."""
        noise = original_noise(context, seed)
        captured["noise"] = noise
        noise_audit.append(tensor_hash(noise))
        return noise

    def track_decoder(module, args, kwargs):
        """Record actual model evaluations and each condition's fingerprint."""
        raw_context = kwargs["context_latents"]
        raw_context_sha256 = tensor_hash(raw_context)
        if editor is not None:
            state = kwargs["hidden_states"]
            edited = editor.apply(state, captured["source"], captured["noise"],
                                  float(kwargs["timestep"][0]))
            # The sampler must integrate from the replaced state, not just predict on it.
            with torch.no_grad():
                state.copy_(edited)
            if row["method"] in DUAL_METHODS:
                gate = editor.last_gate
                if gate is None:
                    raise RuntimeError("Dual-path editor produced no context gate")
                if raw_context.shape[-1] <= 64:
                    raise RuntimeError("Unexpected context latent width")
                source_block = raw_context[..., :64]
                validity = raw_context[..., 64:]
                kwargs["context_latents"] = torch.cat(
                    [source_block * gate.to(source_block.dtype), validity], dim=-1)
        context = kwargs["context_latents"]
        decoder_calls.append({"t": float(kwargs["timestep"][0]),
                              "context_sha256": tensor_hash(context),
                              "raw_context_sha256": raw_context_sha256,
                              "encoder_sha256": tensor_hash(kwargs["encoder_hidden_states"])})

    params = GenerationParams(
        task_type="cover", src_audio=row["source"], reference_audio=row["reference_audio"],
        caption=row["caption"], lyrics=row["lyrics"],
        vocal_language=row.get("vocal_language", "en"), duration=row.get("duration_requested", 20.0),
        inference_steps=8, shift=3.0, guidance_scale=1.0, dcw_enabled=False,
        cover_noise_strength=row["cover_noise_strength"],
        audio_cover_strength=row["audio_cover_strength"], infer_method="ode", sampler_mode="euler",
        thinking=False, use_cot_metas=False, use_cot_caption=False,
        use_cot_lyrics=False, use_cot_language=False, seed=row["seed"])
    config = GenerationConfig(batch_size=1, use_random_seed=False,
                              seeds=[row["seed"]], audio_format="wav")
    hook = handler.model.decoder.register_forward_pre_hook(track_decoder, with_kwargs=True)
    try:
        with patch.object(runtime, "load_dynamic_controller_from_env", return_value=controller), \
                patch.object(runtime, "apply_dynamic_injection", side_effect=tracked_inject), \
                patch.object(handler.model, "prepare_condition", side_effect=tracked_condition), \
                patch.object(handler.model, "prepare_noise", side_effect=tracked_noise):
            # The generation seed only fixes prepare_noise; VAE posterior samples and
            # reference preprocessing also need their RNGs fixed before preprocessing.
            random.seed(row["seed"])
            np.random.seed(row["seed"] % (2 ** 32))
            torch.manual_seed(row["seed"])
            result = generate_music(dit_handler=handler, llm_handler=LLMHandler(),
                                    params=params, config=config, save_dir=str(directory))
    finally:
        hook.remove()
    if not result.success or len(result.audios) != 1:
        raise RuntimeError(result.error or result.status_message)
    if len(decoder_calls) != row["expected_nfe"] or len(noise_audit) != 1:
        raise RuntimeError("Actual NFE/noise differs from the planned protocol")
    if row["method"] in {"uniform", "learned"} and len(controller_calls) != row["expected_nfe"] - 1:
        raise RuntimeError("Injection count differs from the historical seven-transition protocol")
    if not conditions or not conditions[0]["is_cover"]:
        raise RuntimeError("Expected source Cover condition was not prepared")
    actual_cover_steps = sum(call["raw_context_sha256"] == conditions[0]["context_sha256"]
                             and call["encoder_sha256"] == conditions[0]["encoder_sha256"]
                             for call in decoder_calls)
    if actual_cover_steps != row["expected_cover_steps"]:
        raise RuntimeError("Actual source-conditioning steps differ from the plan")
    saved = {**row, "wav": result.audios[0]["path"], "actual_nfe": len(decoder_calls),
             "decoder_calls": decoder_calls, "gate_calls": controller_calls,
             "conditions": conditions, "actual_cover_steps": actual_cover_steps,
             "source_latent_sha256": conditions[0]["source_latent_sha256"],
             "actual_gate_budget": sum(call["gate_mean"] for call in controller_calls),
             "noise_sha256": noise_audit[0], "torch": torch.__version__,
             "runner_sha256": runner_hash,
             "preprocessing_seed": row["seed"],
             "seed_policy": "python_numpy_torch_before_source_and_reference_encoding",
             "enable_normalization": getattr(params, "enable_normalization", None),
             "normalization_db": getattr(params, "normalization_db", None),
             "fade_in_duration": getattr(params, "fade_in_duration", None),
             "fade_out_duration": getattr(params, "fade_out_duration", None),
             "runtime_file": inspect.getfile(runtime),
             "runtime_sha256": hashlib.sha256(Path(inspect.getfile(runtime)).read_bytes()).hexdigest()}
    if editor is not None:
        saved["frame_calls"] = editor.calls
        saved["actual_gate_budget"] = sum(call["gate_mean"] for call in editor.calls)
        saved["context_gate_budget"] = sum(call["context_gate_mean"] for call in editor.calls)
        saved["actual_source_coefficient_sum"] = sum(
            call["source_coefficient"] for call in editor.calls)
    result_path.write_text(json.dumps(saved, indent=2))
    return saved


def main():
    """Default to a CPU-only plan; generation requires explicit --run and a free GPU."""
    args = parser().parse_args()
    plan = json.loads(args.plan.read_text()) if args.plan else build_plan(args)
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard")
    print(json.dumps({key: value for key, value in plan.items() if key != "rows"}, indent=2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_dir / f"plan_shard{args.shard_index}.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise RuntimeError("Plan changed; use a new output directory")
    plan_path.write_text(json.dumps(plan, indent=2))
    if not args.run:
        return
    handler, runtime = initialize(args.gpu)
    for row in plan["rows"][args.shard_index::args.shard_count]:
        saved = generate_one(handler, runtime, row, args.output_dir)
        print(saved["song"], saved["genre"], saved["seed"], saved["arm"], flush=True)
    if args.shard_count == 1:
        rows = [json.loads((args.output_dir / "jobs" / r["job_id"] / "result.json").read_text())
                for r in plan["rows"]]
        (args.output_dir / "generation.json").write_text(json.dumps({**plan, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
