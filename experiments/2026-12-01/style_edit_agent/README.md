# Agent 与参考风格模块实验源码

本目录导出 2026-12-02 的服务器实验源码。当前数据计划和结论以 [进展与下一步](../../../docs/进展与下一步_20261202.md) 为准。本地 Suno 合成使用 [local_suno_data](../../../local_suno_data/README.md)，不需要运行这里的训练。

| 功能 | 主要代码 |
|---|---|
| 自主工具循环和持久化轨迹 | `run_agent.py`、`agent_runtime.py`、`agent_policy.py` |
| 原歌理解、要求规划、模型工具调用 | `source_audio.py`、`audio_understanding.py`、`planning.py`、`native_tool_calls.py`、`lm_policy.py` |
| 歌曲执行与独立结果反馈 | `song_edit_tools.py`、`executor.py`、`feedback.py`、`score_audio.py`、`objective_results.py` |
| 规划/反馈监督数据与语言模型 LoRA | `build_automated_stage1.py`、`build_objective_stage2.py`、`training_data.py`、`train_lm.py` |
| 冻结 MERT、整段分窗、查询汇总、ACE 条件接入 | `music_style_condition.py` |
| 音乐表征与接入诊断 | `probe_frozen_mert_genre.py`、`audit_mert_mapping.py`、`audit_feature_shapes.py`、`audit_frozen_ace_response.py` |
| 适配器预训练、联合小测、文字/音频对照 | `train_style_representation.py`、`train_style_pilot.py`、`run_text_audio_comparison.py` |
| 固定流程与官方基线 | `run_loop.py`、`run_official_baseline.py` |

源码保留旧实验入口与默认参数，以便追溯；其中 VAE 小模块、随机查询、极小数据训练属于历史原型，不能当作已验证的新方案。`*_test.py` 验证接口，不代表音频效果。

这些脚本依赖已有 ACE 项目、模型及验证清单、Covers80 歌词/音频清单、实验计划 JSON 和特征缓存。部分脚本还依赖服务器 ASR 环境及绝对路径，因此不是下载后即可在 Windows/macOS 训练的成品。没有打包权重、数据、模型下载认证信息或 SSH 密钥。导出文件和哈希见 [source_export_manifest_20261202.json](../../../docs/source_export_manifest_20261202.json)。

保留原目录层级后，`executor.py` 可找到同级 `../dual_path_dd/sweep_plan.py` 等已有运行器。跨机资源调度脚本没有导出；GPU 分配需要在服务器另行核实。

新训练必须先完成数据配对验收、独立歌曲划分和条件接口审查，然后显式给出模型、计划、数据与输出目录。当前 `train_style_pilot.py` 的默认计划属于旧开发诊断，不应用新数据直接启动默认命令。
