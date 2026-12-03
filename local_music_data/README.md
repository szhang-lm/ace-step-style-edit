# 替代音乐数据：全量下载

核查日期：2026-12-03。当前优先 **Music Arena**：音频直接由 Hugging Face 托管，已成功下载并完整解码歌曲样本。Suno70k 的外部 CDN 在服务器和用户本地均不可用，暂时停止以它作为训练数据入口。

## 哪些可以用

| 数据集 | 本次固定版本中的规模 | 标注 | 实际核查与用途 |
|---|---|---|---|
| Music Arena | 13,090 个 MP3，全部公开文件约 25.21 GB；8,117 条对比记录 | 用户提示词、歌词字段、生成模型、时长、用户偏好 | 4 个样本通过 SHA256 校验和完整解码；优先作为文字条件微调的候选库 |
| SunoGen (`dhlee3000/SunoGen`) | 3,771 个 MP3，约 16.21 GB | 当前仓库未发现逐歌歌词和曲风描述 | 完整下载并解码 1 首 294.744 秒歌曲；备用扩充库，需要另做转写和音乐标注 |
| JamendoLyrics MultiLang | 79 首真实歌曲；全部公开文件约 0.415 GB | 歌词、逐字及逐行时间、语言等 | 1 首 242.599 秒歌曲通过校验和完整解码；主要留作歌词保持和对齐检查，不并入训练集 |

GB 使用十进制；统计的是固定版本发布的实际文件，不是仓库历史占用空间。样本下载成功只说明本次访问和文件有效，不证明整库下载完成或标注正确。

Music Arena 中，Riffusion 两个版本、Sonauto 两个版本、Lyria 长歌曲版本合计 **2,843 条**同时满足：公开音频、源标注非纯伴奏、非空歌词字段、时长至少 60 秒。按源标注时长合计 **119.433 小时**。它们对应 2,281 组不同的原始提示词＋歌词组合，并不等于 2,843 首独立创作；还有音乐内容去重待做。这是未验收候选池，不是合格训练量。逐模型数量见 [完整统计](evidence/arena_dataset_statistics.json)。

源数据的 `lyrics` 是生成相关文本，**不是独立核实的演唱转写**；部分记录使用不同模型的歌词格式，还含时间或段落标记。`is_instrumental` 是请求属性，也不是实际人声检测结果。原始 `prompt` 有些详细、有些很短，有些混合歌词；它描述用户希望生成的音乐，不能直接证明音频实现了这些属性。后续必须核对实际歌词、提取并检查实际音乐描述，再建立训练条件。

## 默认下载整套，服务器收到后再挑选

Python 3.11 以上，无需 GPU、Git LFS 或额外 Python 包。Windows 可将 `python` 替换为 `py -3`。先在仓库根目录运行：

```bash
python local_music_data/download.py --dataset music-arena --output music_arena_full --workers 8
```

这个命令下载固定版本的**全部 21,221 个公开文件**，包括所有 13,090 个音频，以及原始 JSON、README 等。不会按曲风、歌词、人声、模型或偏好预先删减。没有公开音频的模型只保留源 JSON，脚本不会伪造缺失音频。

备用库也各自默认全量：

```bash
python local_music_data/download.py --dataset sunogen --output sunogen_full --workers 8
python local_music_data/download.py --dataset jamendolyrics --output jamendolyrics_full --workers 8
```

下载地址、原始路径、大小和大文件 SHA256 已固化在 [manifests](manifests)。每个文件使用固定 commit 的 Hugging Face 下载地址，保留原有目录。中断后重跑同一命令：已完成文件会验证大小和可用的 SHA256；`.partial` 文件续传，校验通过后才变成正式文件。每个输出目录生成 `download_status.jsonl` 和 `download_summary.json`，只有 `full_snapshot_complete: true` 才表示本次完整清单通过文件验证。

`--limit` **只用于网络试下载**，不加才是全量获取。目录不要放进 Git；音频回传 CFS。下载失败时保留日志中的错误类型和 HTTP 状态，不分享带认证的代理地址。服务器已经在后台获取 Music Arena；本地下载是独立备用入口，不需要重复下载后覆盖。

## 后续怎么用于当前实验

1. 全量获取后，先排除 ACE 自身生成的音频作为本次主要教师数据。保留源文件和记录，筛选另写清单。
2. 优先验收 Riffusion、Sonauto、Lyria 的长歌曲：独立转写实际唱词，检查遗漏、重复和源歌词一致性；检查音乐描述是否对应音频。用户胜负票只是辅助，不能等同于高质量或正确曲风。
3. 去重并按歌词、提示词和音乐近似关系分组。同一组的所有模型版本和切片只能进入同一数据划分，避免反复使用预设提示词导致训练与测试泄漏。源文件 SHA256 不重复不能证明歌曲内容独立。
4. 先用验收通过的原生文字＋实际歌词微调 ACE LoRA；独立原歌、种子和采样参数匹配，比较原版与微调后的曲风遵循及歌词保持。当前没有开始本批训练，不能预告提升。
5. JamendoLyrics 保持独立评测用途；若研究歌词转写口径，作者建议使用改订歌词的 Jam-ALT，需要另行核查，不能把此对齐基准直接当作完美转写答案。

当前任务是改善生成器文字曲风条件，本批并不提供“同一首歌不同曲风翻唱”的严格监督配对。音频风格编码器的异曲同风格配对仍需单独构造。

## 一手来源与复现证据

- Music Arena 固定版本：`4dbe538410a1c14eb65270839c6fcd150c65c9fe`，[上游说明](https://huggingface.co/datasets/music-arena/music-arena-dataset/blob/4dbe538410a1c14eb65270839c6fcd150c65c9fe/README.md)。作者标注 CC BY 4.0；歌词字段含义、音频未发布的说明以此为准。
- SunoGen 固定版本：`973813b0939d0007ff80994d1e63a1202cb7eac8`，[上游说明](https://huggingface.co/datasets/dhlee3000/SunoGen/blob/973813b0939d0007ff80994d1e63a1202cb7eac8/README.md)。仓库卡片标注 CC BY-ND 4.0，未发现完整生成记录或逐歌属性标注；当前仅确认托管音频可下载，不据文件名推断曲风或真实翻唱关系。
- JamendoLyrics 固定版本：`de188c963fd4539bc769b3feb83582e5a9595e36`，[上游说明](https://huggingface.co/datasets/jamendolyrics/jamendolyrics/blob/de188c963fd4539bc769b3feb83582e5a9595e36/README.md)。
- [音频校验实测](evidence/audio_probe_results.json)：源版本、完整文件 SHA256、实际解码时长、采样率、声道数。4 个 Music Arena、1 个 SunoGen、1 个 JamendoLyrics 样本均完整解码成功；本次未做主观试听。
- [筛选调研](数据源核查_20261203.md)：其他候选及排除原因。
