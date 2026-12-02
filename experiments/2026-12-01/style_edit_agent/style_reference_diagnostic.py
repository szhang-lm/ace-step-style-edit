"""Quantify trained reference dependence and held-out loss under swapped references."""

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v1/pilot_v2"


def main():
    """Compare residual changes and flow loss without changing any model checkpoint."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    snapshot = HERE / "official_baseline_v1/official_snapshot"
    sys.path.insert(0, str(snapshot))
    import torch
    from transformers import AutoModel
    from peft import PeftModel
    from style_condition import StyleConditionEncoder, apply_style_condition
    torch.set_num_threads(2)
    model = AutoModel.from_pretrained(snapshot / "checkpoints/acestep-v15-turbo", trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    rows = [r for r in json.loads((BASE / "plan.json").read_text())["rows"] if r["split"] == "validation"]
    data = {r["item_id"]: {k: v.cuda() for k, v in torch.load(r["tensor"], map_location="cpu", weights_only=True).items()}
            for r in rows}
    results = []
    for mode in ["module", "joint"]:
        checkpoint = BASE / "training" / mode / "final"
        if mode == "joint":
            model.decoder = PeftModel.from_pretrained(model.decoder, checkpoint / "generator_lora")
        saved = torch.load(checkpoint / "style_encoder.pt", map_location="cpu", weights_only=True)
        style = StyleConditionEncoder(**saved["config"]).cuda().eval()
        style.load_state_dict(saved["state_dict"])
        for row in rows:
            pair = data[row["item_id"]]
            wrong = next(r for r in rows if r["song"] != row["song"] and r["direction"] == row["direction"])
            refs = {"correct": pair["reference_latents"], "removed": torch.zeros_like(pair["reference_latents"]),
                    "wrong_song": data[wrong["item_id"]]["reference_latents"]}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                residuals = {name: style(ref.float(), pair["target_text"].float()).to(pair["encoder"]) for name, ref in refs.items()}
                losses = {}
                noise = torch.randn(pair["target"].shape, device="cuda", dtype=torch.bfloat16,
                    generator=torch.Generator(device="cuda").manual_seed(20261203))
                for name, residual in residuals.items():
                    encoder = apply_style_condition(pair["encoder"], pair["text_token_mask"], residual)
                    values = []
                    for value in [.2, .5, .8]:
                        t = torch.tensor([value], device="cuda", dtype=torch.bfloat16)
                        xt = t[:, None, None] * noise + (1 - t[:, None, None]) * pair["target"]
                        pred = model.decoder(hidden_states=xt, timestep=t, timestep_r=t,
                            attention_mask=torch.ones_like(xt[..., 0]), encoder_hidden_states=encoder,
                            encoder_attention_mask=pair["encoder_mask"], context_latents=pair["context"])[0]
                        values.append(float((pred.float() - (noise - pair["target"]).float()).square().mean()))
                    losses[name] = sum(values) / len(values)
            baseline = float(residuals["correct"].float().norm())
            results.append({"mode": mode, "item_id": row["item_id"], "residual_norm": baseline,
                "swap_delta_relative_norm": float((residuals["correct"] - residuals["wrong_song"]).float().norm()) / max(baseline, 1e-9),
                "removed_delta_relative_norm": float((residuals["correct"] - residuals["removed"]).float().norm()) / max(baseline, 1e-9),
                "flow_losses": losses, "correct_reference_better_than_wrong": losses["correct"] < losses["wrong_song"]})
        if isinstance(model.decoder, PeftModel):
            model.decoder = model.decoder.unload()
    path = BASE / "reference_diagnostic.json"
    path.write_text(json.dumps({"rows": results, "scope": "heldout_decoder_loss_reference_dependence_not_style_success"}, indent=2))
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
