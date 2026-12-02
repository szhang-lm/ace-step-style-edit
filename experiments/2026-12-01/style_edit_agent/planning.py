"""Plan source-relative musical changes and produce the existing generator caption."""

import json

from schema import SYSTEM, STYLES, validate
from source_audio import FEATURES, validate_source_report


REQUIREMENTS_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["action", "target_style", "style_attributes", "instrument_preferences",
                 "rhythm_preferences", "avoid", "preserve", "scope", "strength", "clarification"],
    "properties": {
        "action": {"type": "string", "enum": ["edit", "clarify"]},
        "target_style": {"type": ["string", "null"], "enum": sorted(STYLES) + [None]},
        **{key: {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
           for key in ("style_attributes", "instrument_preferences", "rhythm_preferences", "avoid")},
        "preserve": {"type": "array", "items": {"enum": ["lyrics", "main_melody"]}, "uniqueItems": True},
        "scope": {"enum": ["whole_clip"]},
        "strength": {"enum": ["light", "moderate", "strong", None],
                     "description": "null unless user explicitly specifies editing strength"},
        "clarification": {"type": ["string", "null"], "description": "null for edit; question for clarify"}}}

PLAN_PARAMETERS = {
    "type": "object", "required": ["plan"], "additionalProperties": False,
    "properties": {"plan": {
        "type": "object", "required": ["requirements", "change_plan", "generator_input"],
        "additionalProperties": False, "properties": {
            "requirements": REQUIREMENTS_SCHEMA,
            "change_plan": {"type": "array", "items": {
                "type": "object", "required": ["feature", "current", "target", "operation"],
                "additionalProperties": False, "properties": {
                    "feature": {"enum": sorted(FEATURES)},
                    "current": {"description": "copy source_analysis.features[feature].value exactly; null if unknown"},
                    "target": {"type": "string"},
                    "operation": {"enum": ["change", "preserve", "clarify"]}}}},
            "generator_input": {"type": ["object", "null"], "required": ["caption"],
                "additionalProperties": False,
                "properties": {"caption": {"type": "string", "maxLength": 512,
                                            "description": "English target music description"}}}}}}}

PLAN_SYSTEM = SYSTEM + """
当前任务是基于原音频制定编辑计划，上面的字段规则用于外层的requirements字段。
最终只输出三个外层字段：requirements,change_plan,generator_input。
requirements表达用户要求，不能把原曲属性自动变成用户要求。
用户未要求换曲风时，可沿用原音频分析中有证据且本系统支持的曲风；不能把不确定的曲风猜成目标。
change_plan是列表，每项字段为feature,current,target,operation。
feature只能为style,instruments,rhythm,vocals,arrangement,lyrics,main_melody。
current复制source_analysis.features[feature].value；源属性未分析时current为null。
operation为change,preserve或clarify。target是目标的英文短语；clarify可以用中文问题。
根据原曲分析判断需要哪些改变；不确定的现状不能补成事实，涉及关键歧义时要求澄清。
用户要求保留lyrics或main_melody时，change_plan必须包含对应preserve项。
generator_input只包含caption，使用简洁英文描述目标成品，最多512字符。
caption应结合原曲与要求编写，不能只是翻译“减少它”等相对指令；不擅自添加未要求的新乐器。
如果requirements.action为clarify，则generator_input为null，不生成执行指令。
原音频路径、歌词、数值采样参数由执行器绑定，不能在generator_input中编造。
"""


def planning_messages(text, source_analysis, history=None):
    """Keep source observations, user intent and dialogue context distinct."""
    validate_source_report(source_analysis, require_understanding=True)
    payload = {"source_analysis": source_analysis, "user_text": text, "history": history or []}
    return [{"role": "system", "content": PLAN_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def validate_plan(plan, source_analysis):
    """Reject invented current attributes or changes to requested preservation items."""
    validate_source_report(source_analysis, require_understanding=True)
    if not isinstance(plan, dict) or set(plan) != {"requirements", "change_plan", "generator_input"}:
        raise ValueError("Invalid editing plan fields")
    requirements = validate(plan["requirements"])
    changes = plan["change_plan"]
    if not isinstance(changes, list):
        raise ValueError("Change plan must be a list")
    preserved = set()
    for item in changes:
        if not isinstance(item, dict) or set(item) != {"feature", "current", "target", "operation"}:
            raise ValueError("Invalid musical change fields")
        feature = item["feature"]
        if not isinstance(feature, str) or feature not in FEATURES:
            raise ValueError("Invalid musical feature")
        if not isinstance(item["operation"], str) or item["operation"] not in {"change", "preserve", "clarify"}:
            raise ValueError("Invalid change operation")
        if not isinstance(item["target"], str) or not item["target"].strip():
            raise ValueError("Every planned change needs a target or a clarification")
        if item["current"] != source_analysis["features"][feature]["value"]:
            raise ValueError("Plan invented or changed a source observation")
        if feature in requirements["preserve"] and item["operation"] != "preserve":
            raise ValueError("Plan changes a user-requested preservation item")
        if item["operation"] == "preserve":
            preserved.add(feature)
    if not set(requirements["preserve"]).issubset(preserved):
        raise ValueError("Plan omitted a requested preservation item")
    generator = plan["generator_input"]
    if requirements["action"] == "clarify":
        if generator is not None:
            raise ValueError("Unresolved plan cannot contain generation inputs")
    else:
        if any(item["operation"] == "clarify" for item in changes):
            raise ValueError("Unresolved change must make the overall plan request clarification")
        if not isinstance(generator, dict) or set(generator) != {"caption"}:
            raise ValueError("This executor accepts only the supported caption field")
        caption = generator["caption"]
        if not isinstance(caption, str) or not 0 < len(caption.strip()) <= 512:
            raise ValueError("Caption must be nonempty and at most 512 characters")
    return plan
