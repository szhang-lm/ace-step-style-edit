#!/usr/bin/env python3
"""Prepare and collect a local, manual Suno pilot. Python standard library only.

No login, generation API, scraping or network access is performed here.
Collection validates files and declared lineage; it does not certify style,
melody or lyrics. All exported pairs remain development candidates.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlsplit
import wave
import zipfile

HERE = Path(__file__).resolve().parent
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def safe_file(root, path):
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("批次文件不能是符号链接或指向批次目录之外")
    if not path.is_file():
        raise ValueError("缺少文件: " + str(path))
    return path


def probe(path):
    if path.stat().st_size == 0:
        raise ValueError("音频文件为空: " + path.name)
    if shutil.which("ffprobe"):
        result = subprocess.run([
            "ffprobe", "-v", "error", "-show_entries",
            "format=duration:stream=codec_type,codec_name,sample_rate,channels,duration",
            "-of", "json", str(path)], capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise ValueError("ffprobe 无法解码音频: " + path.name)
        info = json.loads(result.stdout)
        audio = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
        if not audio:
            raise ValueError("文件没有音频流: " + path.name)
        duration = float(info.get("format", {}).get("duration", audio.get("duration", 0)))
        if duration <= 0:
            raise ValueError("音频时长无效: " + path.name)
        return {"verified": True, "method": "ffprobe", "duration_seconds": duration,
                "sample_rate": int(audio["sample_rate"]), "channels": int(audio["channels"]),
                "codec": audio.get("codec_name")}
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as stream:
                count, rate = stream.getnframes(), stream.getframerate()
                channels = stream.getnchannels()
                # A valid header alone is insufficient: ensure PCM frames exist.
                width = stream.getsampwidth()
                remaining = count
                while remaining:
                    n = min(remaining, 65536)
                    if len(stream.readframes(n)) != n * channels * width:
                        raise ValueError("WAV 数据被截断: " + path.name)
                    remaining -= n
                if count <= 0 or rate <= 0:
                    raise ValueError("WAV 时长无效: " + path.name)
                return {"verified": True, "method": "python_wave", "duration_seconds": count / rate,
                        "sample_rate": rate, "channels": channels, "codec": "PCM"}
        except wave.Error:
            pass
    return {"verified": False, "method": "file_only",
            "reason": "未安装 ffprobe，暂未验证此格式的解码和时长"}


def validate_plan(plan):
    ids = [j["job_id"] for j in plan["jobs"]]
    if len(ids) != len(set(ids)):
        raise ValueError("批次任务编号重复")
    for job in plan["jobs"]:
        if Path(job["job_id"]).name != job["job_id"] or job["job_id"] in {".", ".."}:
            raise ValueError("任务编号不是安全目录名")
        if job["operation"] not in {"generate", "cover"}:
            raise ValueError("计划任务只能是 generate 或 cover")
        if job["operation"] == "cover" and job["parent_job"] not in ids:
            raise ValueError("计划里的 Cover 缺少原版任务")
    if any(spec[k] not in ids for spec in plan["candidate_pairs"]
           for k in ("source_job", "target_job", "reference_job")):
        raise ValueError("候选配对引用了不存在的任务")
    return plan


def read_plan(batch):
    return validate_plan(json.loads(safe_file(batch, batch / "batch.json").read_text(encoding="utf-8")))


def prepare(args):
    batch = args.batch.resolve()
    plan = validate_plan(json.loads(args.plan.read_text(encoding="utf-8")))
    if batch.exists():
        raise ValueError("批次目录已存在，请换目录；旧数据会保留")
    batch.mkdir(parents=True)
    dump(batch / "batch.json", plan)
    cards = []
    for job in plan["jobs"]:
        directory = batch / job["job_id"]
        directory.mkdir()
        (directory / "lyrics.txt").write_text(job["lyrics"] + "\n", encoding="utf-8")
        (directory / "style.txt").write_text(job["style_prompt"] + "\n", encoding="utf-8")
        dump(directory / "metadata.json", {
            "operation": "generate" if job["operation"] == "generate" else "",
            "selected_file": "", "parent_file": "", "model_version": "",
            "song_url": "", "settings": {}, "notes": "",
            "attempts": {},
        })
        action = "先生成原版" if job["operation"] == "generate" else "从 " + job["parent_job"] + " 的原版做 Cover"
        fields = "".join(
            '<p>' + label + '</p><textarea readonly onclick="this.select()">' + html.escape(value) + '</textarea>'
            for label, value in [("歌词：整段复制", job["lyrics"]), ("曲风要求：整段复制", job["style_prompt"])])
        cards.append('<section><h2>' + html.escape(job["job_id"] + " · " + job["label"])
                     + '</h2><p>' + html.escape(action) + '</p>' + fields
                     + '<p>下载音频放进 <code>' + job["job_id"] + '</code> 文件夹；保留所有尝试。</p></section>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Suno 六条试合成</title><style>body{max-width:900px;margin:32px auto;padding:0 18px;font-family:system-ui;line-height:1.7;background:#f6f7fa;color:#182235}section{background:white;padding:22px;margin:20px 0;border-radius:12px}textarea{box-sizing:border-box;width:100%;min-height:160px;padding:12px;font-size:16px}code{background:#eef1f5;padding:3px 6px}</style>
<h1>Suno 六条试合成</h1><p>按下方顺序操作。点文本框可选中全部，再复制。浏览器中合成，这个页面仅提供歌词、要求和保存目录。</p>
<p>爵士、摇滚版本要使用对应原版的 Cover 操作。若界面没有这项功能，记录为 <code>regenerated_same_lyrics</code> 并保留输出，等待处理；相同歌词重新生成不等于翻唱。</p>
<p>下载后填写每个文件夹的 metadata.json：实际操作、界面显示的模型和设置。没显示的留空。多条输出可在 attempts 中逐条记录；选用哪条填 selected_file。</p>'''
    (batch / "index.html").write_text(page + "".join(cards) + "</html>", encoding="utf-8")
    print("已准备六条任务：" + str(batch / "index.html"))
    print("双击 index.html，在本地浏览器中查看；在 Suno 中合成并下载到对应文件夹。")


def validate_metadata(meta):
    if meta.get("operation", "") not in {"", "generate", "cover", "regenerated_same_lyrics"}:
        raise ValueError("operation 应填 generate / cover / regenerated_same_lyrics 或留空")
    url = meta.get("song_url", "")
    if url:
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in {"suno.com", "www.suno.com"}:
            raise ValueError("song_url 只记录 Suno 公开歌曲链接")
        if parts.query or parts.fragment or parts.username or parts.password:
            raise ValueError("歌曲链接不要包含登录信息、查询参数或片段")
    for key in ("selected_file", "parent_file"):
        name = meta.get(key, "")
        if name and (Path(name).name != name or name in {".", ".."}):
            raise ValueError(key + " 只填文件名")


def collect_batch(batch):
    batch = batch.resolve()
    plan = read_plan(batch)
    assets, selected, metas, warnings = [], {}, {}, []
    hashes, by_job = {}, {}
    for job in plan["jobs"]:
        directory = batch / job["job_id"]
        if directory.is_symlink():
            raise ValueError("任务目录不能是符号链接")
        meta = json.loads(safe_file(batch, directory / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(meta)
        attempts = meta.get("attempts", {})
        if not isinstance(attempts, dict):
            raise ValueError("attempts 必须是按文件名索引的对象")
        metas[job["job_id"]] = meta
        records = []
        for file in sorted(directory.iterdir()):
            if file.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            safe_file(batch, file)
            sha = digest(file)
            if sha in hashes:
                raise ValueError("发现相同音频重复登记：" + hashes[sha] + " 和 " + str(file.relative_to(batch)))
            hashes[sha] = str(file.relative_to(batch))
            current = {**{k: v for k, v in meta.items() if k != "attempts"}, **attempts.get(file.name, {})}
            validate_metadata(current)
            asset = {"asset_id": job["job_id"] + "/" + file.name, "job_id": job["job_id"],
                     "song_id": job["song_id"], "style_id": job["style_id"],
                     "path": file.relative_to(batch).as_posix(), "sha256": sha,
                     "bytes": file.stat().st_size, "audio": probe(file),
                     "declared_operation": current.get("operation", ""),
                     "declared_parent_file": current.get("parent_file", ""),
                     "model_version": current.get("model_version", ""),
                     "song_url": current.get("song_url", ""), "settings": current.get("settings", {}),
                     "notes": current.get("notes", ""), "training_eligible": False}
            records.append(asset)
            assets.append(asset)
        unknown = set(attempts) - {Path(a["path"]).name for a in records}
        if unknown:
            raise ValueError("attempts 记录了不存在的文件：" + ", ".join(sorted(unknown)))
        by_job[job["job_id"]] = records
        choice = meta.get("selected_file", "")
        if choice:
            match = [a for a in records if Path(a["path"]).name == choice]
            if not match:
                raise ValueError("selected_file 不存在: " + job["job_id"] + "/" + choice)
            selected[job["job_id"]] = match[0]
        elif len(records) == 1:
            selected[job["job_id"]] = records[0]
        elif len(records) > 1:
            warnings.append(job["job_id"] + " 有多条输出，请填 selected_file；暂不自动挑选")
        else:
            warnings.append(job["job_id"] + " 尚未下载音频")
    jobs = {j["job_id"]: j for j in plan["jobs"]}
    for asset in assets:
        job = jobs[asset["job_id"]]
        asset["source_asset_id"] = None
        asset["lineage_declared"] = job["operation"] == "generate" and asset["declared_operation"] == "generate"
        if job["operation"] == "cover":
            candidates = by_job[job["parent_job"]]
            parent_name = asset["declared_parent_file"]
            if parent_name:
                parent = next((a for a in candidates if Path(a["path"]).name == parent_name), None)
                if parent is None:
                    raise ValueError("Cover parent_file 未找到原版: " + asset["asset_id"])
            else:
                parent = candidates[0] if len(candidates) == 1 else None
            if parent:
                asset["source_asset_id"] = parent["asset_id"]
            asset["lineage_declared"] = bool(parent and asset["declared_operation"] == "cover"
                                              and parent["declared_operation"] == "generate")
            if not asset["lineage_declared"]:
                warnings.append(asset["asset_id"] + " 未确认实际 Cover 操作或所用原版")
    pairs = []
    for spec in plan["candidate_pairs"]:
        ids = [spec[k] for k in ("source_job", "target_job", "reference_job")]
        if not all(j in selected for j in ids):
            continue
        source, target, reference = [selected[j] for j in ids]
        if source["song_id"] != target["song_id"] or target["song_id"] == reference["song_id"]:
            raise ValueError("配对要求：原版与目标同歌，参考与目标异曲")
        if target["style_id"] != reference["style_id"]:
            raise ValueError("参考与目标风格编号不一致")
        lineage = bool(target["lineage_declared"] and reference["lineage_declared"]
                       and target["source_asset_id"] == source["asset_id"])
        pairs.append({**spec, "source_asset_id": source["asset_id"],
                      "target_asset_id": target["asset_id"], "reference_asset_id": reference["asset_id"],
                      "lineage_declared": lineage,
                      "status": "pending_independent_audio_checks" if lineage else "pending_cover_lineage",
                      "lyrics_verified": False, "melody_verified": False, "style_pair_verified": False,
                      "training_eligible": False, "split": "development_pilot"})
    return {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "provider": "Suno_manual_local", "planned_jobs": len(plan["jobs"]),
            "jobs_with_audio": len([j for j in by_job if by_job[j]]),
            "audio_files": len(assets), "qualified_training_pairs": 0,
            "assets": assets, "candidate_pairs": pairs, "warnings": warnings,
            "measurement_status": "not_run", "split": "development_pilot"}


def collect(args):
    manifest = collect_batch(args.batch)
    dump(args.batch / "manifest.json", manifest)
    print("登记音频 %d 条，已有音频的任务 %d/%d，候选配对 %d 组。" % (
        manifest["audio_files"], manifest["jobs_with_audio"], manifest["planned_jobs"], len(manifest["candidate_pairs"])))
    for warning in manifest["warnings"]:
        print("待补：" + warning)
    print("配对均未通过歌词、旋律和风格检验，不会自动用于训练。")
    return manifest


def pack(args):
    batch, output = args.batch.resolve(), args.output.resolve()
    if output.exists():
        raise ValueError("导出文件已存在，请换文件名")
    if output.is_relative_to(batch):
        raise ValueError("ZIP 请放在批次目录之外")
    manifest = collect(args)
    if not manifest["assets"]:
        raise ValueError("尚无音频，不能打包")
    plan = read_plan(batch)
    paths = [batch / "batch.json", batch / "manifest.json", batch / "index.html"]
    for job in plan["jobs"]:
        for name in ("metadata.json", "lyrics.txt", "style.txt"):
            paths.append(batch / job["job_id"] / name)
    paths.extend(batch / a["path"] for a in manifest["assets"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            safe_file(batch, path)
            archive.write(path, path.relative_to(batch).as_posix())
    print("数据包已生成：" + str(output))


def main():
    parser = argparse.ArgumentParser(description="本地 Suno 手动合成任务与数据登记（不发起网络请求）")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare", help="生成六条任务、歌词、提示和本地网页")
    prepare_parser.add_argument("--batch", type=Path, required=True)
    prepare_parser.add_argument("--plan", type=Path, default=HERE / "pilot_plan.json")
    prepare_parser.set_defaults(func=prepare)
    collect_parser = commands.add_parser("collect", help="登记下载音频、哈希和候选配对")
    collect_parser.add_argument("--batch", type=Path, required=True)
    collect_parser.set_defaults(func=collect)
    pack_parser = commands.add_parser("pack", help="只打包此批次计划、元数据和音频")
    pack_parser.add_argument("--batch", type=Path, required=True)
    pack_parser.add_argument("--output", type=Path, required=True)
    pack_parser.set_defaults(func=pack)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError, KeyError, json.JSONDecodeError, subprocess.TimeoutExpired) as exc:
        print("错误：" + str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
