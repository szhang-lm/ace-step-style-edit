"""Present actual source observations and controls together for listening review."""

import html
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_text())


def main():
    source = read("data/source_reports/Time_omni_caption_cpu.json")
    noise = read("data/audio_controls/Time_white_noise_cpu/noise_response.json")
    asr = read("data/asr_reports/Time_source_cpu.json")
    proposal = read("data/review_proposals/Time_source_aware_decision1.json")[0]
    output = HERE / "source_review"
    output.mkdir(exist_ok=True)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    shutil.copyfile(source["source_path"], audio_dir / "Time_original.wav")
    shutil.copyfile(noise["source_path"], audio_dir / "Time_white_noise.wav")
    shutil.copyfile("/cfs/cfs-h80qwxi5/kkszhang/CosyVoice_Lora/data_pipeline/serve_range.py",
                    output / "serve_range.py")
    for name, value in (("source_report", source), ("noise_report", noise),
                        ("asr_report", asr), ("plan_proposal", proposal)):
        (output / f"{name}.json").write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    escape = html.escape
    cards = []
    for label, path, report in (("原歌 Time（20 秒）", "Time_original.wav", source),
                               ("同长度、同音量的白噪声对照", "Time_white_noise.wav", noise)):
        cards.append(f'<article><h2>{label}</h2><audio controls preload="metadata" src="audio/{path}"></audio>'
                     f'<p>音频模型的原始描述：</p><blockquote>{escape(report["model_response"]["raw_output"])}</blockquote>'
                     '<p class="note">模型确实收到音频；这段描述的音乐属性尚未人工确认。</p></article>')
    plan = proposal["target"]["arguments"]["plan"]
    changes = ''.join(f'<tr><td>{escape(item["feature"])}</td><td>{escape(item["target"])}</td>'
                      f'<td>{escape(item["operation"])}</td></tr>' for item in plan["change_plan"])
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>原歌理解与规划核对</title>
<style>body{font:16px/1.65 system-ui,sans-serif;background:#f4f5f7;color:#17202a;max-width:950px;margin:40px auto;padding:0 20px}article{background:white;border:1px solid #ddd;border-radius:12px;padding:22px;margin:18px 0}audio{width:100%}.note{color:#59636e}blockquote{margin:12px 0;background:#f4f6f8;padding:14px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #ddd}h1{font-size:27px}h2{font-size:20px}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#185da8}</style>
<h1>原歌理解与编辑规划：实际结果核对</h1>
<p>2026-12-01。本页展示原歌、白噪声对照、实际歌词转写和待审核计划。新编辑音频 0 条；训练 0 步；完整自主编辑任务尚未完成。</p>
''' + ''.join(cards)
    page += f'<article><h2>原歌独立歌词转写</h2><p>{escape(asr["text"])}</p>'
    page += '<p class="note">ASR 未输入歌词提示；与历史文本一致，准确性仍需核对。</p></article>'
    page += '<article><h2>待审核的编辑计划</h2><p>用户要求：改成轻柔爵士，歌词和主旋律保留。</p>'
    page += '<p class="note">这是根据真实失败日志整理的标注建议，不是模型成功生成的计划，也没有执行音频生成。</p>'
    page += '<table><tr><th>音乐部分</th><th>目标</th><th>操作</th></tr>' + changes + '</table>'
    page += f'<p>交给歌曲模型的目标描述：</p><blockquote>{escape(plan["generator_input"]["caption"])}</blockquote>'
    page += '<p>未指定配器或编辑强度。保留要求必须用生成音频检查，写进描述不代表已经实现。</p></article>'
    page += '<article><h2>核对材料</h2><p><a href="source_report.json">原歌报告</a> · <a href="noise_report.json">白噪声报告</a> · <a href="asr_report.json">歌词转写</a> · <a href="plan_proposal.json">待审核计划</a></p></article></html>'
    (output / "index.html").write_text(page)
    print(json.dumps({"review_page": str(output / "index.html"), "edited_audio": 0,
                      "review_status": "unreviewed"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
