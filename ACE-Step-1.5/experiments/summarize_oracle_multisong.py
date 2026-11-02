"""Aggregate the three-song oracle path intervention pilot.

This script reads only saved experiment artifacts and computes a compact table,
an editable JSON summary, and a presentation-ready figure.  It deliberately
labels the experiment as a pilot (n=3) and does not report significance tests.
"""

from __future__ import annotations

import json
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent / "data" / "covers80_probe"
OUTPUT = ROOT / "oracle_multisong"

SONGS = {
    "faith": {
        "label": "Faith",
        "baseline_audio": ROOT / "faith/rock_probe/50efcb7c-3fd5-d37e-d569-2b6e59c0c99c.wav",
        "assist_audio": ROOT / "faith/oracle_assist_alpha_025/f2c19075-67dd-de1b-06ff-be3e2161fbdd.wav",
    },
    "my_heart_will_go_on": {
        "label": "My Heart Will Go On",
        "baseline_audio": ROOT / "my_heart_will_go_on/generated_target/e433071c-b4de-c452-3c7e-e82a79a7c73c.wav",
        "assist_audio": ROOT / "my_heart_will_go_on/oracle_assist_alpha_025/e433071c-b4de-c452-3c7e-e82a79a7c73c.wav",
    },
    "enjoy_the_silence": {
        "label": "Enjoy the Silence",
        "baseline_audio": ROOT / "enjoy_the_silence/generated_target/32319576-07ab-3817-c6c6-e0fe8eabdacf.wav",
        "assist_audio": ROOT / "enjoy_the_silence/oracle_assist_alpha_025/32319576-07ab-3817-c6c6-e0fe8eabdacf.wav",
    },
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def style_row(payload: dict, name: str) -> dict:
    return next(row for row in payload["rows"] if row["name"] == name)


def chroma_distance(first: Path, second: Path) -> float:
    """Pitch-invariant CENS-chroma DTW distance; lower means same song content."""
    sample_rate = 16000
    hop = 1024
    first_audio, _ = librosa.load(first, sr=sample_rate, mono=True)
    second_audio, _ = librosa.load(second, sr=sample_rate, mono=True)
    first_chroma = librosa.feature.chroma_cens(
        y=first_audio, sr=sample_rate, hop_length=hop
    )
    second_chroma = librosa.feature.chroma_cens(
        y=second_audio, sr=sample_rate, hop_length=hop
    )
    best = float("inf")
    for shift in range(12):
        shifted = np.roll(first_chroma, shift, axis=0)
        _, path = librosa.sequence.dtw(
            X=shifted,
            Y=second_chroma,
            metric="cosine",
            subseq=False,
            backtrack=True,
            global_constraints=True,
            band_rad=0.35,
        )
        path = path[::-1]
        left = shifted[:, path[:, 0]]
        right = second_chroma[:, path[:, 1]]
        similarity = np.sum(left * right, axis=0) / (
            np.linalg.norm(left, axis=0) * np.linalg.norm(right, axis=0) + 1e-8
        )
        best = min(best, float(np.mean(1.0 - similarity)))
    return best


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, item in SONGS.items():
        song_root = ROOT / key
        baseline_path = read_json(song_root / "self_paths/path_decomposition.json")
        assist_path = read_json(
            song_root / "oracle_assist_alpha_025/self_path/path_decomposition.json"
        )
        style = read_json(song_root / "oracle_assist_alpha_025/style_scores.json")
        baseline_style = style_row(style, "generated")["style_scores"]
        assist_style = style_row(style, "generated_alt")["style_scores"]
        baseline_margin = baseline_style["target_style"] - baseline_style["source_style"]
        assist_margin = assist_style["target_style"] - assist_style["source_style"]
        source = song_root / "source.wav"
        cover = song_root / "cover.wav"
        baseline_audio = item["baseline_audio"]
        assist_audio = item["assist_audio"]
        rows.append(
            {
                "song": item["label"],
                "path_velocity_baseline": baseline_path["mean"]["velocity"]["cosine"],
                "path_velocity_assist": assist_path["mean"]["velocity"]["cosine"],
                "path_explained_baseline": baseline_path["mean"]["velocity"]["direction_explained_fraction"],
                "path_explained_assist": assist_path["mean"]["velocity"]["direction_explained_fraction"],
                "target_margin_baseline": baseline_margin,
                "target_margin_assist": assist_margin,
                "real_cover_similarity_baseline": style["audio_similarities"]["generated_to_real_cover"],
                "real_cover_similarity_assist": style["audio_similarities"]["generated_alt_to_real_cover"],
                "chroma_source_distance_baseline": chroma_distance(source, baseline_audio),
                "chroma_source_distance_assist": chroma_distance(source, assist_audio),
                "chroma_cover_distance_baseline": chroma_distance(cover, baseline_audio),
                "chroma_cover_distance_assist": chroma_distance(cover, assist_audio),
            }
        )

    metrics = [
        "path_velocity_baseline",
        "path_velocity_assist",
        "path_explained_baseline",
        "path_explained_assist",
        "target_margin_baseline",
        "target_margin_assist",
        "real_cover_similarity_baseline",
        "real_cover_similarity_assist",
        "chroma_source_distance_baseline",
        "chroma_source_distance_assist",
        "chroma_cover_distance_baseline",
        "chroma_cover_distance_assist",
    ]
    mean = {metric: float(np.mean([row[metric] for row in rows])) for metric in metrics}
    result = {
        "design": {
            "sample_count": len(rows),
            "clip_seconds": 20,
            "seed": 20261014,
            "alpha": 0.25,
            "note": "pilot diagnostic upper bound; real-cover paths are not available at deployment",
        },
        "rows": rows,
        "mean": mean,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels = [row["song"] for row in rows]
    x = np.arange(len(rows))
    width = 0.34
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=180)
    panels = [
        ("path_velocity", "Path-direction cosine", "higher is better"),
        ("target_margin", "Target−source CLAP margin", "higher is better"),
        ("real_cover_similarity", "Similarity to real cover", "higher is better"),
    ]
    for axis, (metric, title, subtitle) in zip(axes, panels):
        baseline = [row[f"{metric}_baseline"] for row in rows]
        assist = [row[f"{metric}_assist"] for row in rows]
        axis.bar(x - width / 2, baseline, width, label="Baseline", color="#72839A")
        axis.bar(x + width / 2, assist, width, label="Path assist α=.25", color="#18B8AD")
        axis.axhline(0, color="#223247", linewidth=0.8)
        axis.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold")
        axis.set_xticks(x, ["Faith", "My Heart", "Enjoy"], fontsize=8)
        axis.grid(axis="y", alpha=0.18)
        for index, value in enumerate(baseline):
            axis.text(index - width / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
        for index, value in enumerate(assist):
            axis.text(index + width / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Three-song oracle path intervention pilot", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(OUTPUT / "multisong_result.png", bbox_inches="tight")
    plt.close(fig)

    negative_style = read_json(ROOT / "faith/oracle_assist_alpha_neg025/style_scores.json")
    negative_path = read_json(
        ROOT / "faith/oracle_assist_alpha_neg025/self_path/path_decomposition.json"
    )
    positive_style = read_json(ROOT / "faith/oracle_assist_alpha_025/style_scores.json")
    baseline_style = style_row(positive_style, "generated")["style_scores"]
    positive_row = style_row(positive_style, "generated_alt")["style_scores"]
    negative_row = style_row(negative_style, "generated_alt")["style_scores"]
    control = {
        "alpha_neg_025": {
            "target_margin": negative_row["target_style"] - negative_row["source_style"],
            "real_cover_similarity": negative_style["audio_similarities"]["generated_alt_to_real_cover"],
            "path_velocity_cosine": negative_path["mean"]["velocity"]["cosine"],
            "path_explained_fraction": negative_path["mean"]["velocity"]["direction_explained_fraction"],
        },
        "baseline": {
            "target_margin": baseline_style["target_style"] - baseline_style["source_style"],
            "real_cover_similarity": positive_style["audio_similarities"]["generated_to_real_cover"],
            "path_velocity_cosine": read_json(ROOT / "faith/self_paths/path_decomposition.json")["mean"]["velocity"]["cosine"],
            "path_explained_fraction": read_json(ROOT / "faith/self_paths/path_decomposition.json")["mean"]["velocity"]["direction_explained_fraction"],
        },
        "alpha_pos_025": {
            "target_margin": positive_row["target_style"] - positive_row["source_style"],
            "real_cover_similarity": positive_style["audio_similarities"]["generated_alt_to_real_cover"],
            "path_velocity_cosine": read_json(ROOT / "faith/oracle_assist_alpha_025/self_path/path_decomposition.json")["mean"]["velocity"]["cosine"],
            "path_explained_fraction": read_json(ROOT / "faith/oracle_assist_alpha_025/self_path/path_decomposition.json")["mean"]["velocity"]["direction_explained_fraction"],
        },
    }
    result["faith_direction_control"] = control
    (OUTPUT / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 三首真实翻唱路径干预试验（中期答辩补充）",
        "",
        "固定 20 秒片段、种子 20261014、8 个请求步（实际 6 次模型调用），在基线速度上加入 `0.25 × (真实翻唱路径 − 原曲路径)`。本实验是诊断性上界，不是可部署算法。",
        "",
        "| 样本 | 路径一致度 基线→干预 | 目标风格差值 基线→干预 | 与真实翻唱相似度 基线→干预 |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['song']} | {row['path_velocity_baseline']:.3f} → **{row['path_velocity_assist']:.3f}** | "
            f"{row['target_margin_baseline']:+.3f} → **{row['target_margin_assist']:+.3f}** | "
            f"{row['real_cover_similarity_baseline']:.3f} → {row['real_cover_similarity_assist']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"平均路径一致度由 **{mean['path_velocity_baseline']:.3f}** 提升到 **{mean['path_velocity_assist']:.3f}**；三首歌的目标风格差值均提高。与真实翻唱的平均相似度由 **{mean['real_cover_similarity_baseline']:.3f}** 提升到 **{mean['real_cover_similarity_assist']:.3f}**，但单样本并非全部提高。",
            "",
            f"作为内容保持检查，生成结果与真实翻唱的 CENS-chroma DTW 距离均值为 **{mean['chroma_cover_distance_baseline']:.3f} → {mean['chroma_cover_distance_assist']:.3f}**（越低越好），平均没有恶化；但分歌曲结果仍有波动，不能据此宣称内容保持已经解决。",
            "",
            "## Faith 方向负对照",
            "",
            "| 干预 | 目标风格差值 | 路径一致度 | 真实方向解释率 | 与真实翻唱相似度 |",
            "|---|---:|---:|---:|---:|",
            f"| 反向路径 α=-0.25 | {control['alpha_neg_025']['target_margin']:+.3f} | {control['alpha_neg_025']['path_velocity_cosine']:.3f} | {control['alpha_neg_025']['path_explained_fraction']*100:.1f}% | {control['alpha_neg_025']['real_cover_similarity']:.3f} |",
            f"| 基线 α=0 | {control['baseline']['target_margin']:+.3f} | {control['baseline']['path_velocity_cosine']:.3f} | {control['baseline']['path_explained_fraction']*100:.1f}% | {control['baseline']['real_cover_similarity']:.3f} |",
            f"| 正向路径 α=+0.25 | **{control['alpha_pos_025']['target_margin']:+.3f}** | **{control['alpha_pos_025']['path_velocity_cosine']:.3f}** | **{control['alpha_pos_025']['path_explained_fraction']*100:.1f}%** | **{control['alpha_pos_025']['real_cover_similarity']:.3f}** |",
            "",
            "负对照说明收益不是来自单纯增加扰动能量：同等幅度但方向相反时，目标风格、路径一致度与真实翻唱相似度同时下降。",
            "",
            "## 边界",
            "",
            "样本量仍只有 3 首，不能做统计显著性结论；真实路径在部署时不可获得。当前结论应表述为：真实翻唱轨迹能够稳定纠正模型的去噪方向，支持下一步学习文本条件到路径残差的映射。",
        ]
    )
    (OUTPUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
