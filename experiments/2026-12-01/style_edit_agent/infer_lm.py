"""Run an actual local-model normalization check and save raw output for review."""

import argparse
import json
from pathlib import Path
import time

from lm_policy import LanguagePolicy

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="改成轻柔爵士，钢琴和低音提琴为主，鼓轻一点，歌词和主旋律保留。")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--source-analysis", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "data/base_normalization_smoke.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new probe output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    policy = LanguagePolicy(adapter=args.adapter, device=args.device)
    source_analysis = json.loads(args.source_analysis.read_text()) if args.source_analysis else None
    plan = None
    try:
        if args.plan:
            if source_analysis is None:
                raise ValueError("Planning requires a source audio analysis report")
            plan, raw = policy.plan(args.text, source_analysis)
            semantic = plan["requirements"]
        else:
            semantic, raw = policy.normalize(args.text, source_analysis=source_analysis)
    except (ValueError, TypeError, KeyError, RuntimeError) as error:
        failure = {"user_text": args.text, "device": args.device,
                   "elapsed_seconds": time.time() - start, "error": str(error),
                   "model_response": getattr(policy, "last_response", None),
                   "status": "failed_probe; no_valid_plan"}
        args.output.write_text(json.dumps(failure, ensure_ascii=False, indent=2))
        raise
    result = {"user_text": args.text, "requirements": semantic, "raw_output": raw,
              "adapter": str(args.adapter) if args.adapter else None,
              "source_analysis": source_analysis,
              "editing_plan": plan,
              "device": args.device, "elapsed_seconds": time.time() - start,
              "status": "schema_valid; semantic_accuracy_requires_review"}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
