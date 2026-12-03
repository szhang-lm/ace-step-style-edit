# 可控曲风编辑

2026-12-03 最新修正：**先下载完整 Suno70k 数据集，[全量清单和下载说明](local_suno70k/README.md)**。默认获取源文件全部 70,379 首音频及完整原始元数据、歌词和描述，服务器收到后再筛选训练数据。上版 192 首候选不再作为默认下载范围。服务器音频 CDN 不可达，改由本地下载回传；尚未启动本批训练。

2026-12-02 更新：当前先用本地 Suno 合成少量候选，验证训练数据是否成立，再推进参考风格模块。

- **本地合成入口：[local_suno_data/README.md](local_suno_data/README.md)**。提供六条任务、歌词、风格要求、本地网页、下载登记和数据打包工具。
- **当前进展与接下来做什么：[docs/进展与下一步_20261202.md](docs/进展与下一步_20261202.md)**。
- Agent、风格模块和训练诊断代码：[experiments/2026-12-01/style_edit_agent/](experiments/2026-12-01/style_edit_agent/)。这部分是服务器实验源码，权重与数据另行准备。

本地只做合成和登记，无需 GPU、ACE、MERT 或服务器环境。Python 3.10 以上即可；Windows 可用 `py -3` 替代下面的 `python`。

```bash
python local_suno_data/suno_data.py prepare --batch suno_batch_001
```

打开生成的 `suno_batch_001/index.html`，按 01—06 顺序合成并保存。随后：

```bash
python local_suno_data/suno_data.py collect --batch suno_batch_001
python local_suno_data/suno_data.py pack --batch suno_batch_001 --output suno_batch_001.zip
```

这六条只是数据试验。尚无合格的 Suno 训练样本；当前风格模块也尚未证明优于详细文字条件。完整关系、验收标准和后续训练顺序见上述进展文档。
