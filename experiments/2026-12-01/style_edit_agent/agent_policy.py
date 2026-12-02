"""Let the language model choose the next tool from task state and observations."""

import json
import copy

AGENT_SYSTEM = """你是可控曲风编辑智能体，围绕用户的编辑目标自主选择下一步工具。
输入包含用户目标、原音频与候选版本、已知观察、历史动作、剩余预算和可用工具。
根据证据判断当前缺少什么、下一步应分析还是编辑、是否换方案、比较版本、回退或询问。
工具结果可能不完整或失败；可以补充其他分析、修改计划或停止，不能假装工具成功。
原歌分析需要实际音频工具，不能根据歌名或用户的目标推断原音频属性。
执行前需建立明确要求与计划；系统验收要求固定，修改计划不能删掉用户要求。
不确定的观察不能当事实，主旋律与歌词的保留需要实际检查。
根据当前任务选择需要的分析工具，不要求每次把全部工具固定顺序执行。
用户已经给出可执行曲风和偏好时，缺少可选配器、精确速度或编辑强度不需要追问。
例如“改成轻柔爵士，歌词和主旋律保留”是可执行要求；轻柔是曲风属性，不能猜成数值编辑强度。
缺少原曲事实时使用音频分析工具，不能把补充原曲分析的工作推给用户。
可用生成工具暂缺时仍可分析和提交编辑计划，然后如实说明尚未生成。
可简洁说明下一步的目的和证据依据，不输出冗长推理过程。
只输出JSON，字段为action,tool,arguments,message。
action为tool_call、ask_user或finish。
tool_call时tool为当前可用工具名，arguments为该工具参数，message简短说明调用目的。
工具parameters是参数的JSON Schema，只填写对应数据，不能把properties、required或说明文字抄进arguments。
例如提交计划必须action为tool_call且tool为plan_edit，arguments.plan.requirements是要求数据对象。
ask_user时tool为null，arguments为空对象，message为必须澄清的问题。
finish时tool为null，arguments包含audio_id和outcome。
outcome为satisfied、partial或unable；satisfied必须有当前要求下全部检查通过的实际报告。
finish的message说明结果与未完成要求，预算结束不等于全部完成。
不得虚构工具、音频版本、检查结果或超出工具能力的操作。
格式例子（按真实状态选择，不能照抄动作）：
{"action":"tool_call","tool":"analyze_source","arguments":{},"message":"先读取原歌的实际音乐特征"}
{"action":"ask_user","tool":null,"arguments":{},"message":"你希望修改成哪种曲风？"}
"""


def decision_messages(state, tools):
    """Present tools and observations together without prescribing a fixed pipeline."""
    view = copy.deepcopy(state)
    # Raw outputs live in permanent evidence logs. The model needs the actual decisions,
    # observations and errors, without a second copy of each long tool response.
    view["history"] = [{key: value for key, value in entry.items()
                         if key not in {"raw_output", "model_response", "observation"}}
                        for entry in view.get("history", [])]
    # Version/report paths retain full evidence; expose measurements once in current state.
    stored = {"analyze_source": "source_analysis", "plan_edit": "current_plan",
              "generate_edit": "audio_versions", "measure_objective": "objective_reports"}
    view["observations"] = [{"tool": entry["tool"], "completed": True}
                            if entry.get("tool") in stored and view.get(stored[entry["tool"]])
                            else entry for entry in view.get("observations", [])]
    if state.get("evaluation_preference") and state.get("objective_reports"):
        # Use the same measured fields as feedback supervision. Full reports remain
        # saved on disk; extra prose and repeated raw transcription are not decisions.
        keys = ("job_id", "coverage", "word_error_rate", "insertions", "deletions",
                "substitutions", "genre_gain", "genre_margin", "chroma_similarity")
        view["objective_reports"] = {audio_id: {key: report[key] for key in keys}
                                     for audio_id, report in view["objective_reports"].items()}
    payload = {"task_state": view, "available_tools": tools}
    return [{"role": "system", "content": AGENT_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def validate_decision(decision, tools):
    """Check the agent action format before dispatching any tool."""
    fields = {"action", "tool", "arguments", "message"}
    if not isinstance(decision, dict) or set(decision) != fields:
        raise ValueError("Invalid agent decision fields")
    if not isinstance(decision["arguments"], dict):
        raise ValueError("Tool arguments must be an object")
    if not isinstance(decision["message"], str) or not decision["message"].strip():
        raise ValueError("Agent must state the action purpose or result")
    if decision["action"] == "tool_call":
        available = {tool["name"] for tool in tools}
        if decision["tool"] not in available:
            raise ValueError("Agent requested an unavailable tool")
    elif decision["action"] in {"ask_user", "finish"}:
        if decision["tool"] is not None:
            raise ValueError("User questions and final results must not name a tool")
        if decision["action"] == "ask_user" and decision["arguments"]:
            raise ValueError("Clarification cannot silently change requirements")
        if decision["action"] == "finish":
            args = decision["arguments"]
            if set(args) != {"audio_id", "outcome"}:
                raise ValueError("Finish must identify the selected audio and outcome")
            if args["outcome"] not in {"satisfied", "partial", "unable"}:
                raise ValueError("Invalid finish outcome")
    else:
        raise ValueError("Invalid agent action; use tool_call, ask_user or finish. For a tool call set tool to its name.")
    return decision
