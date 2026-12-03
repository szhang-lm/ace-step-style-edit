# 2026-12-03 状态修正

音频外部 CDN 在服务器和用户本地都无法获取，暂停全量下载。已核查可实际下载的替代来源，当前使用 [Music Arena 全量数据](../local_music_data/README.md)。下面保留此前的 Suno70k 清单和工具，不代表音频已可获取。

# 本地下载完整 Suno70k 数据集

2026-12-03 按用户要求修正：**默认下载作者公开元数据中的全部歌曲，保留完整原始标注，之后在服务器筛选训练数据。** 此说明替代上一版“先下载 192 首爵士/摇滚”的默认要求。

## 全量范围

- 全量清单：[full_manifest.jsonl](full_manifest.jsonl)，**70,379 个不同歌曲 ID 和音频链接**，没有曲风、歌词长度、语言、时长或质量过滤。
- 同步保存作者的完整 `suno70k_metadata.jsonl`（147,125,288 字节）、`qwen2_caption_postprocess.json`（18,417,399 字节）和数据说明，逐文件校验 SHA256。原始字段不删除、不改写；源数据缺少歌词或描述的歌曲也下载，缺失留到后续处理。
- 作者数据卡写的是 69,469 首，但本次固定版本的元数据实际有 **70,379 条，ID 全部唯一**。下载以文件实查数量为准。实查统计和哈希见 [full_dataset_summary.json](full_dataset_summary.json)。元数据总时长约 **3,385.57 小时**，不是已经通过音频质量检查的时长。
- 原来的 [acquisition_pilot.json](acquisition_pilot.json)（192 首）和 [candidate_pool.json](candidate_pool.json)（1,262 首）仅保留为历史筛选记录；**它们都不是完整数据集，默认命令不再使用它们**。

作者提供的是歌曲 MP3 链接及标注，音频从 Suno CDN 下载；这里“完整”包括全部音频条目、原始元数据和描述，不额外下载视频、封面或模型权重。链接失效会逐首记录，不因失败将它从清单中删除，也不把部分成功写成全量完成。

## 本地下载命令

已有仓库先更新：

```bash
git pull origin main
```

第一次获取仓库：

```bash
git clone https://github.com/szhang-lm/ace-step-style-edit.git
cd ace-step-style-edit
```

Python **3.11 或以上**，无需第三方 Python 包、GPU 或安装 ACE。Windows 可把 `python` 换成 `py -3.11`，macOS/Linux 可换成 `python3`。以下命令均在仓库根目录执行。

**直接下载完整数据集：**

```bash
python local_suno70k/download_audio.py --workers 8
```

脚本先下载并校验完整标注文件，再逐首获取全量清单中的 MP3，不需要 Suno 合成账号，不发起付费生成。默认保存到 `local_suno70k/acquired_full/`。之前的 192 首脚本和旧目录仍保留；本次使用全量目录，互不覆盖。

建议指定空间足够的磁盘，例如 Windows：

```bash
python local_suno70k/download_audio.py --output D:/music_data/suno70k_full --workers 8
```

macOS/Linux 替换成自己的目录，例如 `--output /data/suno70k_full`。按元数据时长和假设 128–192 kbps MP3 估算，音频可能约 195–293 GB；这是容量估算，实际大小由下载文件决定。打包还需要存放 ZIP 的空间，优先下载到后续可以直接传回服务器的磁盘。

如果只想先验证网络，可临时加 `--limit 4`；它会下载完整标注、只获取前 4 首音频。随后执行上面的**不带 `--limit`** 命令，就会继续下载剩余全部歌曲。

相同命令可反复执行：已登记且大小一致的完整文件跳过；失败文件重试；`.partial` 文件续传。临时网络错误默认额外重试 2 次，403/404 记录为失败，后续重跑仍会尝试。每完成 20 首显示一次进度。全量默认暂不逐首解码，先把文件收齐，服务器再做音频与内容筛选；如果希望本地同时全段解码，安装 ffmpeg 后加 `--decode`。

若 Python 仍无法联网，可设置本地已有的 HTTP/HTTPS 代理；不要把 Cookie、登录信息或代理认证写入 Git。服务器两个代理访问 Suno CDN 都返回 403，所以本次不在服务器继续尝试全量音频下载。

## 怎样确认全部下完

查看输出目录中的 `acquisition_summary.json`：

```json
{
  "dataset_total": 70379,
  "download_complete": 70379,
  "failed_ids": [],
  "not_attempted": 0,
  "full_dataset_complete": true
}
```

以上是**应达到的完成条件示例，不是当前已经完成的结果**。`full_dataset_complete` 为 false 表示有歌曲尚未获取成功；失败 ID 和错误记录会保留。`training_ready` 仍为 0，质量验收由服务器后续完成。

默认目录：

```text
local_suno70k/acquired_full/
├── metadata/
│   ├── README.md
│   ├── suno70k_metadata.jsonl
│   └── qwen2_caption_postprocess.json
├── audio/all/<id>.mp3
├── audio/all/<id>.lyrics.txt
├── audio/all/<id>.caption.txt
├── acquisition_log.jsonl
├── acquisition_summary.json
└── audio_candidates.json
```

每首保存 MP3、歌词侧文件和描述侧文件；无歌词或无对应描述的侧文件可以为空，原始标注仍完整保留。下载记录使用 UTF-8，记录歌曲 ID、路径、字节数、SHA256 和失败类型；下载校验不等于歌词或曲风质量合格。

## 传回服务器

全量目录可直接上传到 CFS，保留 `metadata/`、`audio/` 和记录文件，然后提供目录路径。若需要 ZIP，下载完再执行：

```bash
python local_suno70k/download_audio.py --pack-only --pack suno70k_full.zip
```

指定了其他磁盘时，打包也要传同一个 `--output`：

```bash
python local_suno70k/download_audio.py --output D:/music_data/suno70k_full --pack-only --pack D:/music_data/suno70k_full.zip
```

打包包含已成功下载的音频、全部原始元数据、全量清单与下载记录，支持大 ZIP；每首按 SHA256 检查，不纳入 `.partial` 和无关文件。即使部分链接失败也可交回现有文件，是否全量完成仍以统计文件为准。将目录或 ZIP 放到 `/cfs/cfs-h80qwxi5/kkszhang/song_gene_and_edit_handoff_20261202/` 或其他 CFS 目录，告诉服务器助手路径即可。音频、ZIP 和账号凭据不上传 GitHub。

## 服务器收到数据后

先检查全量清单、哈希、实际时长、重复音频和解码质量，再筛选需要的曲风、语言、歌词及详细描述。保留所有原始数据和筛选原因；原生成歌词可能没有被完整唱出，Qwen 属性描述也可能错误，需要独立检查。待筛选完成后按歌曲及关联版本分训练/验证/测试集，不沿用 192 首清单的划分充当全量划分。

训练仍按已确定的方向：保留 ACE 原生文字条件和歌词通路，先微调生成器 LoRA。自注意力＋交叉注意力约 550 万可训练参数，加前馈层约 1,022 万参数留作对照。接入结构已验证，实际训练未开始。之后同歌词、目标曲风、种子及采样配置比较原版与微调版的曲风、歌词和旋律保持。

用户已有歌曲处理 pipeline 待同步后复用，本次没有查找其文档。完整数据集先下载、服务器后筛选，不再要求用户只下载预选批次。

## 固定来源和验证

作者数据版本 `a3899e7add50f5c189d9fc8cd8e96b90160cd30f`，数据卡与文件地址：

- [数据说明](https://huggingface.co/datasets/lsfhuihuiff/suno70k/blob/a3899e7add50f5c189d9fc8cd8e96b90160cd30f/README.md)
- [全部原始元数据](https://huggingface.co/datasets/lsfhuihuiff/suno70k/resolve/a3899e7add50f5c189d9fc8cd8e96b90160cd30f/suno70k_metadata.jsonl)
- [全部属性描述](https://huggingface.co/datasets/lsfhuihuiff/suno70k/resolve/a3899e7add50f5c189d9fc8cd8e96b90160cd30f/qwen2_caption_postprocess.json)
- [文件大小与 SHA256](metadata_verified.json)、[LoRA 接入证据](lora_injection_audit.json)

全量清单已对照校验后的源文件，70379/70379 个 ID 和下载 URL 一致，无筛选。测试涵盖缺少歌词/描述的歌曲仍保留、跨曲风下载、断点续传、HTTP 截断不误标完成、重跑保留旧成功项、失败重试和打包。尚未验证本地实际全量下载、Windows/macOS 实机、链接全部有效或本批训练效果。
