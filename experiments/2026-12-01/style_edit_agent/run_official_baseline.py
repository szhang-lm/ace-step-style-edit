"""Run pinned upstream Cover code with read-only tracing and existing metrics."""

import argparse
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import sys


def tensor_hash(value):
    """Fingerprint tensor contents without modifying the generation state."""
    import torch
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def generate(handler, row, output, commit):
    """Use official parameters; trace actual decoder evaluations and conditions."""
    import numpy as np
    import torch
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    directory = output / "jobs" / row["job_id"]
    directory.mkdir(parents=True, exist_ok=True)
    saved_path = directory / "result.json"
    runtime_file = Path(inspect.getfile(type(handler.model)))
    runtime_hash = hashlib.sha256(runtime_file.read_bytes()).hexdigest()
    runner_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if saved_path.exists():
        saved = json.loads(saved_path.read_text())
        if (saved["runtime_sha256"] != runtime_hash
                or saved["runner_sha256"] != runner_hash
                or not Path(saved["wav"]).is_file()):
            raise RuntimeError("Existing result has changed code or missing audio")
        return saved

    calls = []

    def observe(module, args, kwargs):
        calls.append({"t": float(kwargs["timestep"][0]),
                      "context_sha256": tensor_hash(kwargs["context_latents"]),
                      "encoder_sha256": tensor_hash(kwargs["encoder_hidden_states"])})

    params = GenerationParams(
        task_type="cover", src_audio=row["source"],
        reference_audio=row["reference_audio"], caption=row["caption"],
        lyrics=row["lyrics"], vocal_language=row["vocal_language"],
        duration=row["duration_requested"], inference_steps=row["steps"],
        seed=row["seed"], shift=row["shift"], dcw_enabled=row["dcw_enabled"],
        audio_cover_strength=row["audio_cover_strength"],
        cover_noise_strength=row["cover_noise_strength"])
    config = GenerationConfig(batch_size=1, use_random_seed=False,
                              seeds=[row["seed"]], audio_format="wav")
    random.seed(row["seed"])
    np.random.seed(row["seed"] % 2**32)
    torch.manual_seed(row["seed"])
    hook = handler.model.decoder.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        result = generate_music(dit_handler=handler, llm_handler=LLMHandler(),
                                params=params, config=config, save_dir=str(directory))
    finally:
        hook.remove()
    if not result.success or len(result.audios) != 1:
        raise RuntimeError(result.error or result.status_message)
    saved = {**row, "wav": result.audios[0]["path"], "actual_nfe": len(calls),
             "decoder_calls": calls, "runtime_file": str(runtime_file),
             "runtime_sha256": runtime_hash, "runner_sha256": runner_hash,
             "official_commit": commit, "generation_params": asdict(params),
             "effective_model_is_turbo": bool(handler.model.config.is_turbo),
             "dcw_resolved": params.dcw_enabled, "torch": torch.__version__,
             "seed_policy": "python_numpy_torch_before_preprocessing",
             "audio_sha256": hashlib.sha256(Path(result.audios[0]["path"]).read_bytes()).hexdigest()}
    saved_path.write_text(json.dumps(saved, ensure_ascii=False, indent=2))
    return saved


def main():
    """Use eight shards by default; merge only after every job has completed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=8)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.output_dir / "plan.json").read_text())
    if args.merge:
        rows = [json.loads((args.output_dir / "jobs" / r["job_id"] / "result.json").read_text())
                for r in plan["rows"]]
        (args.output_dir / "generation.json").write_text(
            json.dumps({**plan, "rows": rows}, ensure_ascii=False, indent=2))
        print(f"merged {len(rows)} official outputs", flush=True)
        return
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(Path(plan["snapshot"]) / "checkpoints")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MPLCONFIGDIR"] = "/tmp/official_baseline_matplotlib"
    for key in list(os.environ):
        if key.startswith("ACESTEP_VOCAL_") or key == "ACESTEP_DYNAMIC_NOISE_CONTROLLER":
            del os.environ[key]
    sys.path.insert(0, plan["snapshot"])
    import torch
    from acestep.handler import AceStepHandler
    torch.set_num_threads(2)
    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=plan["snapshot"], config_path="acestep-v15-turbo", device="cuda",
        use_flash_attention=False, compile_model=False, offload_to_cpu=False,
        offload_dit_to_cpu=False, use_mlx_dit=False)
    if not ok:
        raise RuntimeError(status)
    expected = Path(plan["snapshot"]) / "acestep/models/turbo/modeling_acestep_v15_turbo.py"
    runtime = Path(inspect.getfile(type(handler.model))).read_bytes()
    if runtime != expected.read_bytes() or b"load_dynamic_controller_from_env" in runtime:
        raise RuntimeError("Loaded model code does not match the pinned clean upstream code")
    handler.model.eval().requires_grad_(False)
    for row in plan["rows"][args.shard_index::args.shard_count]:
        saved = generate(handler, row, args.output_dir, plan["commit"])
        print(row["song"], row["genre"], row["arm"], row["seed"],
              saved["actual_nfe"], flush=True)


if __name__ == "__main__":
    main()
