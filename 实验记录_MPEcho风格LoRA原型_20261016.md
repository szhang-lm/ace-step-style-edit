# MPEcho 风格 LoRA 专家原型记录

日期：2026-10-16

## 目的

在 MPEcho 已有的旋律、音素内容约束之外，为 DiT 增加显式的目标曲风适配路径。
第一阶段采用人工指定曲风的硬路由，不训练自动路由器。

## 当前实现

- 基于官方 MPEcho commit `392574a`。
- 冻结 ACE-Step 底模、MPEcho 旋律编码器、音素编码器和 IA-EiLM 条件模块。
- 在每个 DiT block 的自注意力与交叉注意力 `to_q/to_k/to_v/to_out.0`
  投影上加入独立 LoRA 分支。
- 每次训练只激活一个曲风专家，例如 `jazz` 或 `rock`。
- LoRA 的 B 矩阵采用零初始化，因此插入专家时不会改变原始 MPEcho 输出。
- 推理入口支持选择曲风专家并加载单独的 LoRA checkpoint。

默认 rank 16 时，24 层 DiT 的单个曲风专家约有 1573 万个可训练参数。

## 已完成验证

1. 单元测试 6 项全部通过。
2. 零初始化后输出与原线性层一致。
3. Jazz/Rock 路由会调用不同参数分支。
4. 反向传播只产生当前专家的梯度，底模和其他专家均无梯度。
5. 在缩小后的真实 MPEcho DiT 结构上成功注入 8 个投影层：
   一层中的自注意力 4 个投影与交叉注意力 4 个投影。
6. Lightning 风格 checkpoint 可以只加载 LoRA 参数。

以上属于结构与训练通路验证，不是音频效果实验，不能据此声称曲风转换已经改善。

## 服务器最小训练命令

先只训练一个 Jazz 专家，并使用单卡排除多卡问题：

```bash
python trainer_all.py \
  --checkpoint_dir /path/to/ACE-Step-v1-3.5B \
  --ckpt_path /path/to/50000-steps-all.ckpt \
  --dataset_path /path/to/precomputed_jazz_dataset \
  --exp_name style_lora_jazz_r16 \
  --style_name jazz \
  --style_experts jazz \
  --style_lora_rank 16 \
  --style_lora_alpha 16 \
  --style_lora_dropout 0.05 \
  --learning_rate 1e-4 \
  --precision bf16-mixed \
  --devices 1 \
  --accumulate_grad_batches 8 \
  --max_steps 200
```

200 steps 只用于确认 loss、显存和 checkpoint 正常。通过后再扩大到 1000--3000 steps，
并用相同配置单独训练 Rock 专家。

## 权重与运行条件

- ACE-Step v1 3.5B 底模：约 7.71 GiB。
- MPEcho checkpoint：约 0.74 GiB。
- 中文 Phonsa：约 2.86 GiB；RMVPE：约 0.34 GiB。
- 当前 Mac 的 PyTorch 没有 CUDA/MPS 后端，只能完成 CPU 结构验证，不适合完整推理或训练。

## 下一项实验

同一个中文源片段分别生成：

1. MPEcho，仅修改文本提示；
2. MPEcho + Jazz LoRA；
3. MPEcho + Rock LoRA。

除旋律、歌词指标外，必须比较目标风格相似度、源风格残留度，并进行盲听。只有 LoRA
相对文本基线提升了目标风格且没有明显损坏旋律和歌词，才继续开发可学习的 MoE 路由器。
