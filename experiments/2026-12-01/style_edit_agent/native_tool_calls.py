"""Use the verified Qwen tokenizer's own tool-call format without repairing actions."""

import json
import re

from agent_policy import AGENT_SYSTEM, decision_messages, validate_decision

NATIVE_SYSTEM = AGENT_SYSTEM.split("只输出JSON，字段为action,tool,arguments,message。")[0] + """
每轮只调用一个工具，用模型自带的工具调用格式输出函数名和参数。
需要用户补充关键信息时调用ask_user；结束时调用finish。
ask_user和finish是控制动作，不是音频分析工具。
不能宣称未经真实音频逐项检查的结果已经满足全部要求。
plan_edit的requirements只表达用户要求，不能把原歌的忧郁或慢速等观察添加为用户要求。
轻柔对应gentle；未指定编辑强度时strength必须为null。caption使用英文。
例如“轻柔爵士”必须拆为target_style="jazz"、style_attributes=["gentle"]；target_style不能写"gentle jazz"。
change_plan的current逐字复制原歌对应feature的value，未分析则为null。
保留歌词或主旋律时，必须分别列出lyrics和main_melody的preserve项，绝不能写成change。
工具报计划错误时，结合错误修改计划；已有原歌分析不需要重复调用analyze_source。
客观评估模式中，歌词coverage远低于原歌词且生成预算仍有剩余时，可尝试尚未用过的原歌初始化配置。
例如纯噪声版本丢歌词时，可以尝试original_start_17pct或original_start_36pct，再调用measure_objective读取真实指标。
不能因为全部要求尚未认证就直接判定没有可尝试的修正；比较歌词覆盖与曲风增益的权衡，依据实际结果选择。
至少两个实际版本有指标时可compare_versions，再选择部分结果；不把初始化配置的先验优势说成当前音频的实测改善。
只有一版音频时不能compare_versions。先generate_edit选择一个尚未使用的profile，然后measure_objective测量该真实audio_id。
compare_versions参数严格为audio_ids，不是versions；至少两个不同的真实编号。
"""


def input_for(state, tools):
    conversation = decision_messages(state, tools)
    conversation[0]["content"] = NATIVE_SYSTEM
    payload = json.loads(conversation[1]["content"])
    # The tokenizer presents full signatures once; retain names here for data validation.
    payload["available_tools"] = [{"name": tool["name"]} for tool in tools]
    conversation[1]["content"] = json.dumps(payload, ensure_ascii=False)
    signatures = [{"type": "function", "function": tool} for tool in tools]
    if {tool["name"] for tool in tools} & {"ask_user", "finish"}:
        raise ValueError("Control function name collides with an audio tool")
    signatures.extend([
        {"type": "function", "function": {"name": "ask_user", "description": "Ask only a necessary clarification.",
         "parameters": {"type": "object", "required": ["message"], "additionalProperties": False,
                        "properties": {"message": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "finish", "description": "Return an actual result and unresolved requirements.",
         "parameters": {"type": "object", "required": ["audio_id", "outcome", "message"],
                        "additionalProperties": False,
                                       "properties": {"audio_id": {"type": ["string", "null"],
                                                                     "enum": list(state.get("audio_versions", {})) + [None]},
                                       "outcome": {"enum": ["satisfied", "partial", "unable"]},
                                       "message": {"type": "string"}}}}}])
    return {"messages": conversation, "chat_template_tools": signatures, "invocation_format": "qwen_native_tools"}


def feedback_input_for(state, tools):
    """One feedback input contract shared by real inference and supervised states."""
    keys = ("song_id", "user_text", "requirements", "requirements_sha256", "generations_used",
            "max_generations", "comparison_observed")
    view = {key: state[key] for key in keys if key in state}
    view["audio_versions"] = {audio_id: {key: version[key] for key in ("profile", "seed", "caption")}
                              for audio_id, version in state.get("audio_versions", {}).items()}
    metrics = ("job_id", "coverage", "word_error_rate", "insertions", "deletions", "substitutions",
               "genre_gain", "genre_margin", "chroma_similarity")
    view["objective_reports"] = {audio_id: {key: report[key] for key in metrics}
                                 for audio_id, report in state.get("objective_reports", {}).items()}
    history = state.get("history", [])
    # The initial planning adapter already handled the plan and first generation.
    # Feedback training starts after that first audio; omit only this prefix.
    first_generation = next((i for i, entry in enumerate(history)
                             if entry.get("decision", {}).get("tool") == "generate_edit"), None)
    if first_generation is not None and any(entry.get("decision", {}).get("tool") == "plan_edit"
                                            for entry in history[:first_generation]):
        history = history[first_generation + 1:]
    view["history"] = [{"tool": entry["decision"].get("tool"), "action": entry["decision"]["action"],
                        "arguments": entry["decision"]["arguments"],
                        **({"error": entry["error"]} if entry.get("error") else {})}
                       for entry in history if entry.get("decision") and entry["decision"].get("tool") != "plan_edit"]
    ids = list(view["audio_versions"])
    allowed = {"generate_edit", "measure_objective", "compare_versions"}
    definitions = [tool for tool in tools if tool["name"] in allowed]
    # Inference already filters unavailable functions; make scripted supervision use
    # exactly the same legal signatures and actual IDs.
    import copy
    definitions = copy.deepcopy(definitions)
    if len(ids) < 2:
        definitions = [tool for tool in definitions if tool["name"] != "compare_versions"]
    if state["generations_used"] >= state["max_generations"]:
        definitions = [tool for tool in definitions if tool["name"] != "generate_edit"]
    for tool in definitions:
        props = tool["parameters"]["properties"]
        if "audio_id" in props:
            props["audio_id"]["enum"] = ids
        if "audio_ids" in props:
            props["audio_ids"]["items"]["enum"] = ids
    result = input_for(view, definitions)
    result["messages"][0]["content"] = """你是歌曲编辑Agent的反馈决策模型，用户要求由已训练规划模型确定并固定。
只调用一个提供的工具，不输出解释。输入是实际音频版本、独立指标、执行历史和剩余预算。
已有版本尚未测量：measure_objective。只有一个已测量版本且预算允许：尝试另一个generate_edit配置后测量。
至少两版均已测量：compare_versions读取对照，然后finish选择实际版本、outcome=partial。
初始原歌系数提高可能保留歌词，也可能降低曲风增益，不能把先验当当前实测。
修正配置根据歌词coverage与曲风genre_gain权衡；不改用户要求、不编造音频ID、不宣称全部合格。
audio_id必须是输入的真实版本；比较参数为audio_ids，至少两个不同版本。"""
    result["invocation_format"] = "qwen_native_feedback_tools"
    return result


def parse(raw, tools):
    match = re.fullmatch(r"\s*<tool_call>\s*(.*?)\s*</tool_call>\s*", raw, re.DOTALL)
    if match is None:
        raise ValueError("Expected exactly one native tool_call block; no action repair applied")
    call = json.loads(match.group(1))
    if not isinstance(call, dict) or set(call) != {"name", "arguments"} or not isinstance(call["arguments"], dict):
        raise ValueError("Invalid native tool-call fields")
    name, arguments = call["name"], call["arguments"]
    if name == "ask_user":
        if set(arguments) != {"message"}:
            raise ValueError("Invalid clarification arguments")
        decision = {"action": "ask_user", "tool": None, "arguments": {}, "message": arguments["message"]}
    elif name == "finish":
        if set(arguments) != {"audio_id", "outcome", "message"}:
            raise ValueError("Invalid finish arguments")
        decision = {"action": "finish", "tool": None,
                    "arguments": {key: arguments[key] for key in ("audio_id", "outcome")},
                    "message": arguments["message"]}
    else:
        # Deterministic protocol decoding, not an inferred decision or success label.
        decision = {"action": "tool_call", "tool": name, "arguments": arguments,
                    "message": f"调用 {name}"}
    return validate_decision(decision, tools)


def target_text(decision):
    if decision["action"] == "tool_call":
        name, arguments = decision["tool"], decision["arguments"]
    elif decision["action"] == "ask_user":
        name, arguments = "ask_user", {"message": decision["message"]}
    elif decision["action"] == "finish":
        name, arguments = "finish", {**decision["arguments"], "message": decision["message"]}
    else:
        raise ValueError("Unsupported decision target")
    return '<tool_call>\n' + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + '\n</tool_call>'
