"""Write authored semantic seed examples for pipeline testing and human review."""

import json
from pathlib import Path

from prepare_pilot import requirements
from schema import messages

HERE = Path(__file__).resolve().parent


def cores():
    """Keep paraphrases together and explicitly label ambiguous/unsupported requests."""
    return [
        (["改成爵士。", "把这首歌换成爵士风格。"], requirements("jazz")),
        (["做一个摇滚版。", "曲风换成摇滚。"], requirements("rock")),
        (["换成民谣。", "做成民谣风格。"], requirements("folk")),
        (["改成电子音乐。", "把曲风换成电子。"], requirements("electronic")),
        (["换成古典风格。", "做个古典版本。"], requirements("classical")),
        (["改成布鲁斯。", "曲风变成蓝调。"], requirements("blues")),
        (["轻柔的爵士版。", "爵士风格要轻柔。"], requirements("jazz", ["gentle"])),
        (["有力量的摇滚。", "摇滚版要有力量。"], requirements("rock", ["powerful"])),
        (["爵士版，钢琴为主。", "变成爵士，主要用钢琴。"],
         requirements("jazz", instruments=["piano"])),
        (["民谣版，以原声吉他为主。", "改成民谣，主要配器是原声吉他。"],
         requirements("folk", instruments=["acoustic guitar"])),
        (["电子版，突出合成器。", "改成电子，以合成器为主。"],
         requirements("electronic", instruments=["synthesizer"])),
        (["摇滚版，电吉他突出。", "改成摇滚，突出电吉他。"],
         requirements("rock", instruments=["electric guitar"])),
        (["爵士，钢琴和低音提琴为主。", "改成爵士，主要用钢琴与低音提琴。"],
         requirements("jazz", instruments=["piano", "double bass"])),
        (["爵士，鼓轻一点。", "换成爵士，鼓要轻。"],
         requirements("jazz", rhythm=["light drums"])),
        (["摇滚，鼓突出一些。", "改成摇滚，突出鼓。"],
         requirements("rock", rhythm=["prominent drums"])),
        (["爵士版，不要重鼓。", "改成爵士，避免重鼓。"],
         requirements("jazz", avoid=["heavy drums"])),
        (["民谣，不要电吉他。", "民谣版，避免电吉他。"],
         requirements("folk", avoid=["electric guitar"])),
        (["爵士版，歌词别改。", "改成爵士，保留歌词。"],
         requirements("jazz", preserve=["lyrics"])),
        (["摇滚版，主旋律保留。", "改成摇滚，别改主旋律。"],
         requirements("rock", preserve=["main_melody"])),
        (["民谣版，歌词和主旋律保留。", "改成民谣，别改歌词与主旋律。"],
         requirements("folk", preserve=["lyrics", "main_melody"])),
        (["只做轻度爵士化。", "轻度改成爵士。"], requirements("jazz", strength="light")),
        (["做中等强度的摇滚编辑。", "中等程度改成摇滚。"], requirements("rock", strength="moderate")),
        (["强烈改成电子风格。", "做强度很大的电子曲风编辑。"],
         requirements("electronic", strength="strong")),
        (["更有味道一点。", "弄得更好听。"],
         requirements(None, clarification="请说明目标曲风或具体希望改变的方面。")),
        (["快一点但速度完全不变。", "增加速度，同时速度不能改变。"],
         requirements(None, clarification="要提高速度，还是保持原速度？")),
        (["只改第十五秒的一个音符。", "把十五秒那一拍的具体音符换掉。"],
         requirements(None, clarification="当前仅支持整段曲风编辑；是否改为整段编辑要求？")),
        (["换成雷鬼。", "改成reggae。"],
         requirements(None, clarification="首轮支持爵士、摇滚、民谣、电子、古典和布鲁斯，是否选择其中一种？")),
        (["轻柔爵士，钢琴、低音提琴为主，鼓轻一点，保留歌词和主旋律。",
          "歌词和主旋律不改，做轻柔爵士，钢琴与低音提琴突出，鼓要轻。"],
         requirements("jazz", ["gentle"], ["piano", "double bass"], ["light drums"],
                      preserve=["lyrics", "main_melody"])),
        (["摇滚，电吉他和鼓突出，歌词和主旋律保留。",
          "保留歌词及主旋律，改成摇滚，突出电吉他和鼓。"],
         requirements("rock", instruments=["electric guitar"], rhythm=["prominent drums"],
                      preserve=["lyrics", "main_melody"]))]


def main():
    """Make a family-held-out engineering split; it is not a final thesis dataset."""
    output = {"train": [], "validation": []}
    review = []
    held_out = {6, 10, 16, 21, 25, 28}
    for index, (texts, target) in enumerate(cores()):
        split = "validation" if index in held_out else "train"
        for text_index, user_text in enumerate(texts):
            row = {"id": f"core{index:03d}_text{text_index}", "family_id": f"core{index:03d}",
                   "messages": messages(user_text) + [{"role": "assistant",
                       "content": json.dumps(target, ensure_ascii=False)}],
                   "target": target, "review_status": "authored_needs_human_review",
                   "purpose": "engineering_smoke_only"}
            output[split].append(row)
            review.append({"user_text": user_text, "target": target, "family_id": row["family_id"]})
    for split, rows in output.items():
        (HERE / "data" / f"seed_{split}.jsonl").write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n")
    (HERE / "data/seed_review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2))
    (HERE / "data/seed_manifest.json").write_text(json.dumps(
        {"cores": len(cores()), "train": len(output["train"]),
         "validation": len(output["validation"]), "human_verified": 0,
         "purpose": "pipeline smoke; exclude from final accuracy claims"}, indent=2))
    print({split: len(rows) for split, rows in output.items()})


if __name__ == "__main__":
    main()
