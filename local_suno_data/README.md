# 本地 Suno 合成与数据交接

先合成两首原创歌曲，每首保留一个原版，再从这个原版制作爵士、摇滚两个 Cover，共六条音频。你现在只需操作网页和下载，不要求主观评分。

脚本负责准备任务、保存元数据、计算文件哈希、检查登记关系、打包。合成由你本地 Suno 网页执行。当前没有接入自动合成 API，也不会读取账号或发起付费请求。网页入口和功能以你的实际界面为准。

## 1. 准备任务

下载仓库后，在仓库目录执行。Python 3.10 以上，无第三方 Python 依赖；Windows 可把 `python` 换成 `py -3`，macOS 可换成 `python3`。

```bash
python local_suno_data/suno_data.py prepare --batch suno_batch_001
```

双击 `suno_batch_001/index.html`。页面里提供完整歌词、风格要求和保存目录；点文本框可选中全部再复制。相同内容也分别保存在任务目录中的 `lyrics.txt` 和 `style.txt`。

| 顺序 | 保存目录 | 在 Suno 中做什么 |
|---|---|---|
| 01 | `01_a_source` | 用歌曲 A 的歌词、原版风格要求生成原版 |
| 02 | `02_a_jazz` | 对选定的 A 原版执行 Cover，改成爵士 |
| 03 | `03_a_rock` | 对同一个 A 原版执行 Cover，改成摇滚 |
| 04 | `04_b_source` | 用歌曲 B 的歌词、原版风格要求生成原版 |
| 05 | `05_b_jazz` | 对选定的 B 原版执行 Cover，改成爵士 |
| 06 | `06_b_rock` | 对同一个 B 原版执行 Cover，改成摇滚 |

两首歌的爵士要求相同，摇滚要求相同，方便检查不同歌曲是否能得到足够接近的风格。提示一致只是构造候选，不能直接证明音频风格一致。

生成原版时，把准备好的歌词作为自定义歌词输入。制作 Cover 时，保留对应原版及其歌词，填入目标风格要求；不要把“相同歌词重新生成一首歌”登记为 Cover。若当前账号或界面没有实际 Cover 功能，先保存输出，在元数据中填 `regenerated_same_lyrics`，后续单独处理。

每次得到的音频都下载到对应任务目录，保留原文件格式和所有尝试。支持 WAV、MP3、FLAC、M4A、OGG、AAC；不用先转码。如果原版有多个候选，选定一个，两个风格版本都基于它；其余原版仍保留。

## 2. 记录实际操作

每个任务目录已生成 `metadata.json`，用文本编辑器填写。原版的 `operation` 已填 `generate`；实际做了 Cover 后，给对应目录填 `cover`。界面未显示的模型或参数留空，不猜数值。

例如 `02_a_jazz/metadata.json`：

```json
{
  "operation": "cover",
  "selected_file": "jazz_take1.mp3",
  "parent_file": "source_take1.mp3",
  "model_version": "填写界面显示的版本，没显示则留空",
  "song_url": "",
  "settings": {},
  "notes": "填写实际改动和失败情况，允许留空",
  "attempts": {}
}
```

`selected_file` 是本目录选定音频的文件名；只有一条时可以留空。`parent_file` 是对应原版目录里真正用于这次 Cover 的音频文件名；原版只有一条时可自动关联，有多条时必须明确填写。公开歌曲链接可记录在 `song_url`，不要放登录链接、Cookie 或账号凭据。

多次尝试使用同一设置时可共用上面的字段。各次设置、来源原版不同，在 `attempts` 按文件名补充覆盖字段：

```json
{
  "jazz_take2.mp3": {
    "operation": "cover",
    "parent_file": "source_take1.mp3",
    "model_version": "",
    "song_url": "",
    "settings": {},
    "notes": "第二次尝试"
  }
}
```

这是 `metadata.json` 中 `attempts` 字段的内容。不要只保留效果最好的输出，否则无法统计实际成功率。

## 3. 登记并交回

```bash
python local_suno_data/suno_data.py collect --batch suno_batch_001
python local_suno_data/suno_data.py pack --batch suno_batch_001 --output suno_batch_001.zip
```

`collect` 生成 `manifest.json`，记录音频、SHA256、实际操作、原版关系和四组候选配对。缺任务、缺实际 Cover 记录、多个输出未选择时会提示待补；允许先交回部分结果。完全没有音频不能打包。

电脑装有 `ffprobe` 时会检查音频可解码、时长、采样率和声道；没有时可验证普通 PCM WAV，其余格式登记为“解码待查”，仍可交回。数据包只包含该批计划、歌词、提示、元数据和音频。

后续把 `suno_batch_001.zip` 放回服务器项目目录，并提供路径。音频和数据包不用上传 GitHub。

## 这批数据具体验证什么

1. A 原版 → A 爵士/摇滚：真实 Cover 是否保留歌词顺序、旋律乐句和歌曲结构。
2. A 爵士 ↔ B 爵士、A 摇滚 ↔ B 摇滚：异曲参考和目标的配器、律动等是否足够接近。
3. 爵士 ↔ 摇滚：不同目标风格是否确实可区分，同时没有明显内容损坏。

由此形成四组候选：A 原版＋B 爵士参考→A 爵士；B 原版＋A 爵士参考→B 爵士；摇滚同理。登记只检查文件和声明的关系，歌词、旋律、风格仍需服务器独立测量。

全部样本固定为 `development_pilot`，`training_eligible=false`。两首歌的切片、两个生成版本都不能当成大量独立训练歌曲，不能把这四组再拆成互不泄漏的训练和测试。
