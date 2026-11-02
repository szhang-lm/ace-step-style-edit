"""ACE-Step loading and conditioning setup for the paired allocator smoke test."""

from argparse import Namespace
from pathlib import Path

import torch

from acestep.constants import DEFAULT_DIT_INSTRUCTION
from acestep.handler import AceStepHandler


def initialize_handler() -> AceStepHandler:
    """Load the ACE-Step Turbo model on Apple MPS."""
    handler = AceStepHandler()
    status, ok = handler.initialize_service(
        project_root=str(Path(__file__).resolve().parents[1]),
        config_path="acestep-v15-turbo", device="mps", use_flash_attention=False,
        compile_model=False, offload_to_cpu=False, offload_dit_to_cpu=False,
        quantization=None, use_mlx_dit=False,
    )
    if not ok:
        raise RuntimeError(status)
    return handler


def prepare_pair(handler: AceStepHandler, args: Namespace) -> dict[str, torch.Tensor]:
    """Encode the pair and prepare fixed source/style conditioning tensors."""
    lyrics = (
        args.lyrics.read_text(encoding="utf-8").strip()
        if args.lyrics is not None
        else ""
    )
    return prepare_pair_inputs(
        handler,
        source=args.source,
        target=args.target,
        lyrics=lyrics,
        caption=args.caption,
        vocal_language=args.vocal_language,
    )


def prepare_pair_inputs(
    handler: AceStepHandler,
    *,
    source: Path,
    target: Path,
    lyrics: str,
    caption: str,
    vocal_language: str = "en",
) -> dict[str, torch.Tensor]:
    """Encode one source/target direction from in-memory text metadata."""
    source_audio = handler.process_src_audio(str(source))
    reference_audio = handler.process_reference_audio(str(source))
    target_audio = handler.process_src_audio(str(target))
    service = handler._prepare_generate_music_service_inputs(
        actual_batch_size=1, processed_src_audio=source_audio,
        audio_duration=source_audio.shape[-1] / handler.sample_rate,
        captions=caption, lyrics=lyrics, vocal_language=vocal_language,
        instruction=DEFAULT_DIT_INSTRUCTION, task_type="cover",
    )
    batch = handler._prepare_batch(
        captions=service["captions_batch"], global_captions=service["global_captions_batch"],
        lyrics=service["lyrics_batch"], target_wavs=service["target_wavs_tensor"],
        refer_audios=[[reference_audio]],
        metas=service["metas_batch"], vocal_languages=service["vocal_languages_batch"],
        instructions=service["instructions_batch"], task_type="cover",
    )
    payload = handler._unpack_service_processed_data(handler.preprocess_batch(batch))
    handler._ensure_silence_latent_on_device()
    with handler._load_model_context("model"):
        encoder, encoder_mask, context = handler.model.prepare_condition(
            text_hidden_states=payload["text_hidden_states"],
            text_attention_mask=payload["text_attention_mask"],
            lyric_hidden_states=payload["lyric_hidden_states"],
            lyric_attention_mask=payload["lyric_attention_mask"],
            refer_audio_acoustic_hidden_states_packed=payload[
                "refer_audio_acoustic_hidden_states_packed"
            ],
            refer_audio_order_mask=payload["refer_audio_order_mask"],
            hidden_states=payload["src_latents"],
            attention_mask=torch.ones_like(payload["src_latents"][..., 0]),
            silence_latent=handler.silence_latent, src_latents=payload["src_latents"],
            chunk_masks=payload["chunk_mask"], is_covers=payload["is_covers"],
        )
    with handler._load_model_context("vae"):
        target = handler._encode_audio_to_latents(target_audio).unsqueeze(0)
    length = min(payload["src_latents"].shape[1], target.shape[1])
    return {"source": payload["src_latents"][:, :length].detach(),
            "target": target[:, :length].to(payload["src_latents"]).detach(),
            "encoder": encoder.detach(), "encoder_mask": encoder_mask.detach(),
            "context": context[:, :length].detach()}
