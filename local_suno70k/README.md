# 本地下载曲风微调数据

2026-12-03。下载的是 SongEcho 作者公开的 **Suno70k 歌曲**，无需重新生成，也不调用付费合成 API。清单包含歌曲下载链接、完整原始歌词字段和 Qwen 整理的音乐属性描述。服务器已取得并校验元数据，但两个代理访问 Suno CDN 均返回 403，**本次服务器新增歌曲音频为 0，尚未启动这批数据的训练**。

## 下载哪一批

先下载 [acquisition_pilot.json](acquisition_pilot.json) 中的 192 首候选。爵士、摇滚交替排列，前 4 首即各 2 首，方便先测试网络。

| 曲风 | 候选歌曲 | 元数据时长 | 训练 / 验证 / 测试候选 |
|---|---:|---:|---:|
| 爵士 | 96 | 4.86 小时 | 77 / 11 / 8 |
| 摇滚 | 96 | 4.80 小时 | 74 / 11 / 11 |
| 合计 | 192 | 9.66 小时 | 151 / 22 / 19 |

这些是**元数据初筛候选**。尚未核验实际歌词完整度、英语语言、曲风和音频质量，因此不能写成 9.66 小时高质量训练数据。描述是音乐属性列表，并非逐首人工撰写的精细描述；例如包含人声类型、钢琴/吉他/贝斯/鼓、情绪和速度词。具体 BPM、调性也可能有误，后续不会未经核验直接作为硬条件。

初筛要求：原标签与描述一致，爵士和摇滚不冲突；是原始生成而非编辑裁剪；时长 60–240 秒；去掉方括号标签后至少 50 个英文词；描述至少 5 个属性，包含人声与乐器，并排除明显无歌词/通用占位描述。作者的原始歌词是生成输入，可能包含未实际演唱的部分，下载后还要独立转写检查。

完整 [candidate_pool.json](candidate_pool.json) 是 1,262 首、元数据约 63.33 小时的备选池，其中爵士 112 首/5.66 小时、摇滚 1,150 首/57.67 小时。先验收小批次，再决定扩充，不能把两类不均衡的数据直接混成“几十小时足够”。

## 本地操作

仓库主分支 `main`：已有仓库在根目录执行 `git pull origin main`；首次下载可执行：

```bash
git clone https://github.com/szhang-lm/ace-step-style-edit.git
cd ace-step-style-edit
```

Python **3.11 或以上**，无需第三方 Python 包。Windows 可将 `python` 换为 `py -3.11`，macOS/Linux 可换为 `python3`。在仓库根目录执行；`ffprobe` 和 `ffmpeg` 可选，未安装时仍可下载，解码检查留到服务器完成。

先试 4 首：

```bash
python local_suno70k/download_audio.py --limit 4 --workers 2
```

确认出现 `download_complete: 4` 后，下载整批并打包：

```bash
python local_suno70k/download_audio.py --workers 4 --pack suno70k_pilot_192.zip
```

出现个别链接失效可先交回已有结果，错误类型会记录。再次执行同一命令会跳过已完整下载的文件，`.partial` 文件支持续传；打包前按 SHA256 检查文件是否被改动。

若只需打包已经下载的文件，不再请求网络：

```bash
python local_suno70k/download_audio.py --pack-only --pack suno70k_pilot_192.zip
```

若希望把下载放在其他磁盘：

```bash
python local_suno70k/download_audio.py --output D:/music_data/suno70k --workers 4 --pack D:/music_data/suno70k_pilot_192.zip
```

macOS/Linux 把 `D:/music_data/suno70k` 换成自己的目录即可。若本地 Python 仍无法联网，可给 Python 配置自己已有的 HTTP/HTTPS 代理；不要把 Cookie、登录凭据或代理认证提交到仓库。

只想查看或手动下载某首歌，打开清单中的 `audio_url`。所有地址形如：

```text
https://cdn1.suno.ai/<歌曲id>.mp3
```

手动下载应保留清单对应的 `<id>.mp3` 文件名，后续由服务器重新登记；自动脚本不会假定手工文件已经通过质量验收。

默认文件位置：

```text
local_suno70k/acquired/
├── audio/jazz/<id>.mp3
├── audio/jazz/<id>.lyrics.txt
├── audio/jazz/<id>.caption.txt
├── audio/rock/...
├── acquisition_log.jsonl
├── acquisition_summary.json
└── audio_candidates.json
```

`download_complete` 表示下载已正常结束；`audio_verified` 表示有 ffmpeg 时通过全段解码和时长检查；`training_ready` 仍为 false，等待服务器核验歌词和曲风。文件哈希只证明文件一致，不能证明音乐质量。

## 交回服务器与后续实验

将 ZIP 放到 `/cfs/cfs-h80qwxi5/kkszhang/song_gene_and_edit_handoff_20261202/`，把路径发给服务器上的助手。音频、ZIP、账号和模型权重不上传 GitHub。

收到音频后，依次完成：

1. 核对清单和哈希、全段解码、重复音频与实际时长，按来源/歌词组保持训练、验证和测试隔离。
2. 独立 ASR 检查实际歌词是否匹配；描述和实际曲风互相核验，去除错误属性、纯伴奏、明显截断与低质量歌曲。保留筛选原因，统计最终通过率及有效小时数。
3. 保留 ACE 原生文字条件和歌词通路，先训练生成器 LoRA。第一版覆盖自注意力和交叉注意力，rank=8 / alpha=16，约 550 万可训练参数；加前馈层约 1,022 万参数作为后续对照。结构接入已验证，数值训练尚未进行。
4. 初始用 4 卡、bf16、每卡 batch=1、梯度累积=4、学习率 1e-4、梯度检查点；先小批验证梯度、保存/加载及真实生成，再依据独立验证集选择步数，不沿用旧的两首歌反复训练结论。
5. 同歌词、目标描述、种子和调用配置比较原版与微调版。分别检查目标曲风、歌词保持与旋律保持，先验证文字生成，再做未见歌曲 Cover；数据量和训练损失不能代替效果证据。

同一创作者、相同规范化歌词、同创作者相同标题的关系先合并再划分；这能避免已知版本泄漏，后续还需音频去重和近似歌词检查。当前测试候选为预留数据，不参与选步数或调整阈值；最终独立 Cover 测试集另行固定。

你之前的歌曲处理 pipeline 留待同步后复用，本次没有查找其文档或重写它。这批候选用于**文字条件的曲风生成微调**，不要求原歌与跨曲风版本强配对；音频参考条件替代文字是之后的研究。

## 来源与限制

- 作者数据说明：[SongEcho / Suno70k 数据卡](https://huggingface.co/datasets/lsfhuihuiff/suno70k/blob/a3899e7add50f5c189d9fc8cd8e96b90160cd30f/README.md)。版本固定为 `a3899e7add50f5c189d9fc8cd8e96b90160cd30f`。
- 元数据及描述：[suno70k_metadata.jsonl](https://huggingface.co/datasets/lsfhuihuiff/suno70k/resolve/a3899e7add50f5c189d9fc8cd8e96b90160cd30f/suno70k_metadata.jsonl)、[qwen2_caption_postprocess.json](https://huggingface.co/datasets/lsfhuihuiff/suno70k/resolve/a3899e7add50f5c189d9fc8cd8e96b90160cd30f/qwen2_caption_postprocess.json)。哈希见 [metadata_verified.json](metadata_verified.json)。
- 生成器 LoRA 接入证据：[lora_injection_audit.json](lora_injection_audit.json)，对当前 decoder 结构执行 PEFT 注入，并检查仅 LoRA 参数可训练；未运行数值前向或新歌曲训练。
- 作者发布的是元数据和歌曲链接；公开链接可能失效。描述是自动属性，数据集声明的元数据许可不等于已核验每条音频的完整使用授权，论文需记录来源及数据用途。

本地脚本已在服务器用模拟下载、临时音频和断点文件测试；尚未在 Windows/macOS 实机或本地真实 Suno 下载环境验证。
