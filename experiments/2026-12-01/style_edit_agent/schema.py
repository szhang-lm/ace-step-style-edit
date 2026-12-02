"""Validate semantic requirements without silently dropping user constraints."""

import hashlib
import json

from source_audio import validate_source_report

STYLES = {"jazz", "rock", "folk", "electronic", "classical", "blues"}
PRESERVE = {"lyrics", "main_melody"}
FIELDS = {"action", "target_style", "style_attributes", "instrument_preferences",
          "rhythm_preferences", "avoid", "preserve", "scope", "strength", "clarification"}
SYSTEM = """你是歌曲曲风编辑指令解析器。根据用户描述和对话历史输出一个JSON对象，不输出解释。
字段必须是action,target_style,style_attributes,instrument_preferences,rhythm_preferences,
avoid,preserve,scope,strength,clarification。
action为edit或clarify。曲风只能为jazz,rock,folk,electronic,classical,blues。
style_attributes、instrument_preferences、rhythm_preferences、avoid是英文短语列表。
preserve只能包含lyrics和main_melody；按用户要求记录，未撤销的历史要求继续保留。
scope只能为whole_clip。strength只能为light,moderate,strong或null；未明确指定就填null。
输入可包含source_analysis原音频分析。参考其有证据的观察理解相对要求；不确定和未分析的内容不能当事实。
原曲属性不是用户目标，不得把原曲配器自动转成用户要求。原曲资料由音频分析模块提供，你不能冒充听过音频。
不凭空增加乐器或保留要求。冲突、没有目标、模糊或暂不支持的请求输出clarify和具体澄清问题。
clarify时target_style可以为null；edit时clarification为null。不能虚构接口或精确数值。
"""


def validate(requirements):
    """Reject malformed, unsupported and contradictory semantic records."""
    if not isinstance(requirements, dict) or set(requirements) != FIELDS:
        raise ValueError("Semantic fields do not match schema")
    action = requirements["action"]
    if action not in {"edit", "clarify"}:
        raise ValueError("Unsupported action")
    style = requirements["target_style"]
    if style not in STYLES and not (action == "clarify" and style is None):
        raise ValueError("Unsupported style")
    for key in ("style_attributes", "instrument_preferences", "rhythm_preferences",
                "avoid", "preserve"):
        values = requirements[key]
        if not isinstance(values, list):
            raise ValueError(f"Invalid list: {key}")
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"Invalid text: {key}")
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate value: {key}")
    if not set(requirements["preserve"]).issubset(PRESERVE):
        raise ValueError("Unsupported preservation request")
    if requirements["scope"] != "whole_clip":
        raise ValueError("Timestamp editing is outside this pilot")
    if requirements["strength"] not in {None, "light", "moderate", "strong"}:
        raise ValueError("Invalid strength")
    clarification = requirements["clarification"]
    if action == "edit" and clarification is not None:
        raise ValueError("Edit must not contain an unresolved clarification")
    if action == "clarify" and (not isinstance(clarification, str) or not clarification.strip()):
        raise ValueError("Clarification must state a question")
    return requirements


def fingerprint(requirements):
    """Bind every feedback round to the same acceptance requirements."""
    validate(requirements)
    raw = json.dumps(requirements, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def messages(user_text, history=None, source_analysis=None):
    """Build the shared inference/training conversation template."""
    payload = {"user_text": user_text, "history": history or []}
    if source_analysis is not None:
        validate_source_report(source_analysis, require_understanding=True)
        payload["source_analysis"] = source_analysis
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
