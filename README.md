# 可控曲风编辑

2026-12-03 最新修正：**Suno70k 音频服务器和用户本地均无法获取，当前改用 [Music Arena 全量下载说明](local_music_data/README.md)**。直接托管的音乐样本已下载并完整解码，已开始服务器全量获取 13,090 个公开音频及原始标注，收到后再筛选。另提供 SunoGen 的 3,771 首托管音频备用库；其歌词和风格描述需要补标注。尚未完成全量下载或本批训练。旧 [Suno70k 清单](local_suno70k/README.md) 保留为历史。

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
