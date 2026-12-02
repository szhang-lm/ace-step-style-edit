"""Measure correct/wrong/absent fixed-reference effects at identical latent states."""

import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE/"style_module_v2/frozen_mert_ace_reading_20261202"


def main():
    os.environ["HF_HUB_OFFLINE"]="1"
    snapshot=HERE/"official_baseline_v1/official_snapshot"
    sys.path.insert(0,str(snapshot))
    import torch
    from transformers import AutoModel
    from peft import PeftModel
    from music_style_condition import FrozenMertConditioner,replace_style_caption
    torch.set_num_threads(2)
    model=AutoModel.from_pretrained(snapshot/"checkpoints/acestep-v15-turbo",trust_remote_code=True,
        torch_dtype=torch.bfloat16,attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    saved=torch.load(BASE/"fixed_style_encoder.pt",map_location="cpu",weights_only=True)
    style=FrozenMertConditioner(**saved["config"]).cuda().eval();style.load_state_dict(saved["state_dict"])
    rows=[r for r in json.loads((BASE/"plan.json").read_text())["rows"] if r["split"]=="validation"]
    pairs={r["item_id"]:{k:v.cuda() for k,v in torch.load(r["tensor"],map_location="cpu",weights_only=True).items()} for r in rows}
    records=[]
    with torch.no_grad():
        for trained in [False,True]:
            if trained:model.decoder=PeftModel.from_pretrained(model.decoder,BASE/"training/ace_reading/final/generator_lora").eval()
            for row in rows:
                pair=pairs[row["item_id"]]
                wrong=next(r for r in rows if r["song"]!=row["song"])
                correct=style(pair["music_segment_features"].float())
                incorrect=style(pairs[wrong["item_id"]]["music_segment_features"].float())
                noises=torch.randn(pair["target"].shape,generator=torch.Generator(device="cuda").manual_seed(20261203),device="cuda",dtype=torch.bfloat16)
                for tval in [.2,.5,.8,1.0]:
                    t=torch.tensor([tval],device="cuda",dtype=torch.bfloat16)
                    latent=t[:,None,None]*noises+(1-t[:,None,None])*pair["target"]
                    predictions={};losses={};attention={}
                    for name,tokens in [("correct",correct),("wrong",incorrect),("absent",None)]:
                        states,mask=pair["encoder"],pair["encoder_mask"]
                        if tokens is not None:states,mask=replace_style_caption(states,mask,torch.zeros_like(mask),tokens)
                        output=model.decoder(hidden_states=latent,timestep=t,timestep_r=t,
                            attention_mask=torch.ones_like(latent[...,0]),encoder_hidden_states=states,
                            encoder_attention_mask=mask,context_latents=pair["context"],output_attentions=True)
                        predictions[name]=output[0].float()
                        losses[name]=float((predictions[name]-(noises-pair["target"]).float()).square().mean())
                        if tokens is not None:attention[name]=[float(w[...,-1].float().mean()) for w in output[2] if w is not None]
                    reference=predictions["correct"]
                    records.append({"trained":trained,"item_id":row["item_id"],"t":tval,"target_flow_MSE":losses,
                        "correct_wrong_relative_prediction_delta":float((reference-predictions["wrong"]).norm()/reference.norm()),
                        "correct_absent_relative_prediction_delta":float((reference-predictions["absent"]).norm()/reference.norm()),
                        "style_attention_mass_by_layer":attention})
            if trained:model.decoder=model.decoder.unload()
            print(json.dumps({"trained":trained,"completed_records":len(records)}),flush=True)
    (BASE/"decoder_response_audit.json").write_text(json.dumps({"rows":records,"scope":"fixed_state_causal_input_response_not_generated_style_success"},indent=2))


if __name__=="__main__":main()
