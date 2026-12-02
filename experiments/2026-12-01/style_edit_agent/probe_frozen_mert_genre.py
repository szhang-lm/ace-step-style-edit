"""Frozen all-layer MERT genre probe on the published artist-filtered GTZAN split."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from music_style_condition import MusicStyleConditioner

HERE = Path(__file__).resolve().parent
BASE = HERE / "style_module_v2/gtzan_frozen_probe"
PILOT = HERE / "style_module_v2/text_audio_pilot"


def extract(rank, world):
    import librosa
    from transformers import AutoModel, Wav2Vec2FeatureExtractor
    os.environ["HF_HUB_OFFLINE"] = "1"
    directory = HERE / "style_module_v2/models/MERT-v1-95M"
    verified = json.loads((directory / "verified_download.json").read_text())
    for name, entry in verified["files"].items():
        with (directory / name).open("rb") as f: digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != entry["sha256"]: raise ValueError("Changed MERT files")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=True).cuda().eval().requires_grad_(False)
    adapters = {}
    for name, path in {"initial": PILOT / "training/music_adapter/initial/style_encoder.pt",
                       "pretrained": PILOT / "representation_pretraining/style_encoder.pt",
                       "joint": PILOT / "training/representation_joint_v1/final/style_encoder.pt"}.items():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        adapter = MusicStyleConditioner(**saved["config"]).cuda().eval().requires_grad_(False)
        adapter.load_state_dict(saved["state_dict"])
        adapters[name] = adapter
    destination = BASE / "features"
    destination.mkdir(exist_ok=True)
    rows = json.loads((BASE / "manifest.json").read_text())["rows"][rank::world]
    failures = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            output = destination / (row["id"].replace("/", "__") + ".pt")
            if output.exists(): continue
            try:
                wave, sr = librosa.load(row["audio"], sr=24000, mono=True)
                segments = [wave[left:left+120000] for left in range(0,len(wave),120000)]
                if len(segments)>1 and len(segments[-1])<sr:
                    import numpy as np
                    segments[-2] = np.concatenate([segments[-2],segments[-1]])
                    segments.pop()
                processed = processor(segments, sampling_rate=sr, return_tensors="pt", padding=True)
                values = processed.input_values
                mask = torch.arange(values.shape[-1])[None] < torch.tensor([len(s) for s in segments])[:,None]
                hidden = model(values.cuda(), attention_mask=mask.long().cuda(), output_hidden_states=True).hidden_states
                counts = model._get_feat_extract_output_lengths(torch.tensor([len(s) for s in segments])).tolist()
                means, stats = [], []
                for index, count in enumerate(counts):
                    frames = torch.stack([h[index,:count].float() for h in hidden])
                    mean, std = frames.mean(1), frames.std(1,unbiased=False)
                    means.append(mean)
                    stats.append(torch.cat([mean,std],dim=-1))
                stats = torch.stack(stats)
                weights = torch.tensor([len(s) for s in segments], device="cuda", dtype=torch.float32)
                weights = weights / weights.sum()
                record = {"layer_mean": torch.einsum("s,slf->lf",weights,torch.stack(means)).cpu(),
                          "layer_mean_std": torch.einsum("s,slf->lf",weights,stats).cpu(),
                          "encoder_revision": verified["revision"], "audio_sha256": row["sha256"],
                          "seconds": len(wave)/sr, "window_count": len(segments),
                          "adapter_output": {n: adapter(stats[None]).mean(1).cpu()[0] for n,adapter in adapters.items()}}
                torch.save(record, output)
                print(json.dumps({"rank":rank,"complete":i+1,"total":len(rows),"id":row["id"]}),flush=True)
            except Exception as e:
                failures.append({"id":row["id"],"error":str(e)[:400]})
                print(json.dumps(failures[-1]),flush=True)
    (BASE / f"extract_rank{rank}_result.json").write_text(json.dumps({"rows":len(rows),"failures":failures},indent=2))


def evaluate():
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    rows = json.loads((BASE / "manifest.json").read_text())["rows"]
    missing = [r["id"] for r in rows if not (BASE / "features" / (r["id"].replace("/","__")+".pt")).exists()]
    exclusions = json.loads((BASE / "decode_exclusions.json").read_text()) if (BASE / "decode_exclusions.json").exists() else []
    permitted = {r["id"] for r in exclusions}
    if set(missing) != permitted: raise ValueError(f"Incomplete extraction: {missing}")
    rows = [r for r in rows if r["id"] not in permitted]
    records = [torch.load(BASE / "features" / (r["id"].replace("/","__")+".pt"),map_location="cpu",weights_only=True) for r in rows]
    labels = sorted({r["genre"] for r in rows})
    y = torch.tensor([labels.index(r["genre"]) for r in rows])
    masks = {s: torch.tensor([r["split"]==s for r in rows]) for s in ["train","validation","test"]}
    if set(r["sha256"] for r in rows if r["split"]=="train") & set(r["sha256"] for r in rows if r["split"]!="train"):
        raise ValueError("Exact audio duplicates across splits")
    onehot = torch.nn.functional.one_hot(y[masks["train"]],len(labels)).double()
    candidates = {}
    for kind in ["layer_mean","layer_mean_std"]:
        data = torch.stack([r[kind] for r in records])
        for layer in range(data.shape[1]): candidates[f"{kind}_layer{layer}"]=data[:,layer]
    for name in records[0]["adapter_output"]:
        candidates[f"old_adapter_{name}"]=torch.stack([r["adapter_output"][name] for r in records])
    evaluated, fitted = {}, {}
    # Fit only on training recordings. Select layer, pooling and regularization
    # using validation; the test set is scored only for the selected candidate.
    for name, original in candidates.items():
        original=original.double()
        mean=original[masks["train"]].mean(0)
        scale=original[masks["train"]].std(0,unbiased=False).clamp_min(1e-5)
        x=(original-mean)/scale
        x=x / x.shape[-1]**0.5
        x=torch.cat([x,torch.ones(len(x),1,dtype=x.dtype)],dim=-1)
        training=x[masks["train"]]
        kernel=training@training.T
        eigenvalues,eigenvectors=torch.linalg.eigh(kernel)
        projected=eigenvectors.T@onehot
        options=[]
        for alpha in [0.001,0.01,0.1,1.0,10.0]:
            dual=eigenvectors@(projected/(eigenvalues.clamp_min(0)+alpha)[:,None])
            weights=training.T@dual
            pred=(x[masks["validation"]]@weights).argmax(-1)
            acc=float((pred==y[masks["validation"]]).float().mean())
            balanced=float(balanced_accuracy_score(y[masks["validation"]].numpy(),pred.numpy()))
            options.append({"alpha":alpha,"validation_accuracy":acc,"validation_balanced_accuracy":balanced})
        selected=max(options,key=lambda a:(a["validation_balanced_accuracy"],a["alpha"]))
        alpha=selected["alpha"]
        weights=training.T@(eigenvectors@(projected/(eigenvalues.clamp_min(0)+alpha)[:,None]))
        evaluated[name]={"selected":selected,"regularization_options":options}
        fitted[name]=(mean.float(),scale.float(),weights.float(),x)
        print(json.dumps({"candidate":name,**selected}),flush=True)
    raw_names=[n for n in evaluated if n.startswith("layer_")]
    best=max(raw_names,key=lambda n:evaluated[n]["selected"]["validation_balanced_accuracy"])
    mean,scale,weights,x=fitted[best]
    pred=(x[masks["test"]].float()@weights).argmax(-1)
    test={"accuracy":float((pred==y[masks["test"]]).float().mean()),
          "balanced_accuracy":float(balanced_accuracy_score(y[masks["test"]].numpy(),pred.numpy())),
          "confusion_matrix":confusion_matrix(y[masks["test"]].numpy(),pred.numpy()).tolist()}
    # Reference-retrieval comparison: every query is a test recording and all
    # candidates are different training recordings. No same-recording matches.
    retrieval={}
    for name in [best,"old_adapter_initial","old_adapter_pretrained","old_adapter_joint"]:
        mu,sd,_,_=fitted[name]
        z=torch.nn.functional.normalize((candidates[name]-mu)/sd,dim=-1)
        similarity=z[masks["test"]]@z[masks["train"]].T
        retrieved=y[masks["train"]][similarity.argmax(-1)]
        retrieval[name]={"top1_genre_accuracy":float((retrieved==y[masks["test"]]).float().mean()),
                         "balanced_accuracy":float(balanced_accuracy_score(y[masks["test"]].numpy(),retrieved.numpy()))}
    torch.save({"feature_name":best,"mean":mean,"scale":scale,"linear_probe_weights":weights,"labels":labels,
                "selection_uses_test":False},BASE/"selected_frozen_feature.pt")
    result={"state":"completed","encoder_frozen":True,"split_counts":{s:int(m.sum()) for s,m in masks.items()},
            "decode_exclusions":exclusions,
            "labels":labels,"chance_balanced_accuracy":0.1,"validation_candidates":evaluated,
            "selected_feature":best,"selected_feature_test":test,"different_recording_genre_retrieval":retrieval,
            "limits":["GTZAN broad genres do not validate fine musical attributes or disentanglement from singer.",
                      "Artist separation follows the published filtered split; identity labels were not independently audited.",
                      "Overlap with MERT pretraining is unknown; this is a representation diagnostic, not a new SOTA result.",
                      "Old adapters have not been trained on GTZAN; this diagnoses retained information, not final fairness.",
                      "Test scores are not used for choosing the MERT layer or pooling."]}
    (BASE/"genre_probe_result.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"selected_feature":best,"test":test,"retrieval":retrieval}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--evaluate",action="store_true");p.add_argument("--rank",type=int,default=0);p.add_argument("--world",type=int,default=1)
    args=p.parse_args();torch.set_num_threads(2)
    if args.evaluate:evaluate()
    else:extract(args.rank,args.world)
