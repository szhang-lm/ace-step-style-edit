"""Use one local instruction model for normalization and feedback planning."""

import json
from pathlib import Path

from executor import PROFILES
from feedback import validate_report
from schema import fingerprint, messages, validate
from source_audio import validate_source_report
from planning import planning_messages, validate_plan
from agent_policy import decision_messages

HERE = Path(__file__).resolve().parent
CORRECTION_SYSTEM = """你是歌曲编辑反馈修正器。只输出JSON，不解释。
用户requirements和requirements_sha256是固定验收要求，不允许修改或放宽。
报告包含实际音频检查；insufficient_evidence不能视为合格。
输出字段为action,requirements_sha256,profile,extra_caption,reason。
action只能为edit,stop,rollback,clarify；profile只能为source_weak,source_medium,source_strong或null。
source_weak、source_medium、source_strong只改变原歌条件使用步数，不保证任何效果。
edit必须指定profile；其他动作profile和extra_caption为null。
不得编造听感或成功结果，不能把歌词保留失败忽略。全部要求已满足才可以称合格。
预算用完、报告证据不足或没有可靠修正时停止并说明原因；内容变差可以回退。
"""


class LanguagePolicy:
    """Load the base or trained adapter once and retain every raw model response."""

    def __init__(self, model_path=None, adapter=None, device="cpu", tool_format="native", planning_adapter=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = Path(model_path or HERE / "models/Qwen2.5-3B-Instruct")
        if not (path / "download_verified.json").is_file():
            raise ValueError("Model download is not verified")
        verified = json.loads((path / "download_verified.json").read_text())
        self.metadata = {"model_id": verified["model_id"], "revision": verified["revision"],
                         "model_path": str(path.resolve()),
                         "adapter_path": str(Path(adapter).resolve()) if adapter else None,
                         "device": device}
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
            if planning_adapter:
                self.model.load_adapter(planning_adapter, adapter_name="planning")
                self.metadata["planning_adapter_path"] = str(Path(planning_adapter).resolve())
        elif planning_adapter:
            raise ValueError("Planning adapter requires a feedback adapter")
        self.planning_adapter = planning_adapter
        self.model.eval()
        self.device = device
        if tool_format not in {"native", "json"}:
            raise ValueError("Unsupported tool invocation format")
        self.tool_format = tool_format
        self.metadata["tool_format"] = tool_format

    def generate_text(self, conversation, chat_template_tools=None):
        """Retain the original model output and exact tokenizer tool format."""
        import torch
        options = {"tools": chat_template_tools} if chat_template_tools else {}
        inputs = self.tokenizer.apply_chat_template(conversation, tokenize=True,
                    add_generation_prompt=True, return_tensors="pt", return_dict=True, **options)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False,
                                         pad_token_id=self.tokenizer.eos_token_id)
        raw = self.tokenizer.decode(output[0, inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True).strip()
        self.last_response = {"raw_output": raw, "device": self.device}
        return raw

    def generate_json(self, conversation):
        """Reject invalid outputs rather than silently falling back to hand-written labels."""
        raw = self.generate_text(conversation)
        candidate = raw
        if candidate.startswith("```json") and candidate.endswith("```"):
            candidate = candidate[7:-3].strip()
        try:
            parsed = json.loads(candidate)
        except ValueError as error:
            self.last_response["parse_error"] = str(error)
            raise ValueError(f"Invalid JSON model output: {raw}") from error
        self.last_response["parsed"] = parsed
        return parsed, raw

    def normalize(self, text, history=None, source_analysis=None):
        result, raw = self.generate_json(messages(text, history, source_analysis))
        return validate(result), raw

    def plan(self, text, source_analysis, history=None):
        result, raw = self.generate_json(planning_messages(text, source_analysis, history))
        return validate_plan(result, source_analysis), raw

    def decide(self, state, tools):
        if self.planning_adapter:
            selected = "default" if state.get("audio_versions") else "planning"
            self.model.set_adapter(selected)
            self.metadata["active_adapter"] = selected
        model_input = self.decision_input(state, tools)
        if self.tool_format == "json":
            return self.generate_json(model_input["messages"])
        from native_tool_calls import parse
        raw = self.generate_text(model_input["messages"], model_input["chat_template_tools"])
        return parse(raw, tools), raw

    def decision_input(self, state, tools):
        if self.tool_format == "native":
            if self.planning_adapter and state.get("audio_versions"):
                from native_tool_calls import feedback_input_for
                return feedback_input_for(state, tools)
            from native_tool_calls import input_for
            return input_for(state, tools)
        return {"messages": decision_messages(state, tools), "invocation_format": "json_action"}

    def correct(self, requirements, report, history, budget_remaining, source_analysis=None):
        validate_report(requirements, report)
        payload = {"requirements": requirements, "requirements_sha256": fingerprint(requirements),
                   "audio_report": report, "history": history, "budget_remaining": budget_remaining}
        if source_analysis is not None:
            validate_source_report(source_analysis, require_understanding=True)
            payload["source_analysis"] = source_analysis
        result, raw = self.generate_json([
            {"role": "system", "content": CORRECTION_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
        fields = {"action", "requirements_sha256", "profile", "extra_caption", "reason"}
        if set(result) != fields or result["requirements_sha256"] != fingerprint(requirements):
            raise ValueError("Correction changed the checklist or returned invalid fields")
        if result["action"] not in {"edit", "stop", "rollback", "clarify"}:
            raise ValueError("Invalid correction action")
        if result["action"] == "edit":
            if result["profile"] not in PROFILES or not isinstance(result["extra_caption"], str):
                raise ValueError("Invalid executable correction")
            if budget_remaining < 1:
                raise ValueError("Correction exceeds generation budget")
        elif result["profile"] is not None or result["extra_caption"] is not None:
            raise ValueError("Non-edit actions cannot carry executable parameters")
        if not isinstance(result["reason"], str) or not result["reason"].strip():
            raise ValueError("Correction must state its reason")
        return result, raw
