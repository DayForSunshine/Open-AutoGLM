#!/usr/bin/env python3
"""
Export trajectories recorded with `main.py --record-dir` into multimodal SFT
data for ms-swift / LLaMA-Factory, in the same layout as
scripts/convert_android_control.py, so the two datasets can be mixed.

Each recorded step becomes one sample, rebuilt from the exact text the agent
put into its context:

    system:    the system prompt used for that episode
    user/assistant pairs for earlier steps (text only, as in agent.py)
    user:      <image>{text the model saw at this step}
    assistant: <think>...</think><answer>...</answer>      (training target)

Which episodes and steps are used:
  - Episodes labeled "success": every step whose action executed successfully.
  - Any other episode (failed, unlabeled) is used only if a step was corrected
    by hand: its steps up to and including the first corrected step.
  - After a corrected step, the recorded steps followed the wrong action, so
    they are dropped.
  - Steps with "exclude": true are never used as targets (they stay in history).

Reviewing by hand, in <record-dir>/episodes/<id>/episode.json:
    "label": "success" | "fail"
    step "corrected_action":   e.g. "do(action=\"Tap\", element=[512,830])"
    step "corrected_thinking": replacement thinking text (optional)
    step "exclude": true

Usage:
    python scripts/export_trajectories.py \\
        --record-dir ./recordings --output-dir ./data/traj_sft \\
        --format swift --app 美团 --app 高德地图
"""

import argparse
import glob
import json
import os
import shutil
import sys
from collections import Counter
from typing import Any


def build_samples(
    episode: dict[str, Any], episode_dir: str, args: argparse.Namespace, stats: Counter
) -> list[dict[str, Any]]:
    steps = episode.get("steps", [])
    corrected_idx = next(
        (
            i
            for i, s in enumerate(steps)
            if "corrected_action" in s or "corrected_thinking" in s
        ),
        None,
    )
    label = episode.get("label")
    if label == "success":
        last = corrected_idx if corrected_idx is not None else len(steps) - 1
    elif corrected_idx is not None:
        last = corrected_idx
    else:
        stats[f"skipped_episodes:label={label}"] += 1
        return []

    if args.app:
        apps = {s.get("current_app") for s in steps}
        if not apps & set(args.app):
            stats["skipped_episodes:app_filter"] += 1
            return []

    system = episode["system_prompt"]
    history: list[dict[str, Any]] = []
    samples = []
    for step in steps[: last + 1]:
        idx = step["index"]
        corrected = "corrected_action" in step or "corrected_thinking" in step
        thinking = step.get("corrected_thinking", step["thinking"])
        action = step.get("corrected_action", step["action"])
        answer = f"<think>{thinking}</think><answer>{action}</answer>"
        user_text = step["user_text"]

        is_target = not step.get("exclude") and (
            corrected or step.get("result", {}).get("success", False)
        )
        if is_target:
            images = []
            content = user_text
            if step.get("image"):
                name = f"rec_{episode['episode_id']}_{idx:03d}.png"
                dst = os.path.join(args.output_dir, "images", name)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(episode_dir, step["image"]), dst)
                images = [f"images/{name}"]
                content = "<image>" + user_text
            else:
                stats["samples_without_screenshot"] += 1
            messages = (
                [{"role": "system", "content": system}]
                + history
                + [
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": answer},
                ]
            )
            samples.append(
                {
                    "messages": messages,
                    "images": images,
                    "episode_id": episode["episode_id"],
                    "step": idx,
                }
            )
            stats["samples"] += 1
            stats["samples_corrected" if corrected else "samples_recorded"] += 1
        else:
            stats["skipped_steps:" + ("excluded" if step.get("exclude") else "action_failed")] += 1

        assistant = {"role": "assistant", "content": answer}
        if args.format == "swift":
            assistant["loss"] = False
        history = history + [{"role": "user", "content": user_text}, assistant]

    stats["episodes"] += 1
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Export recorded trajectories to SFT data")
    parser.add_argument("--record-dir", required=True, action="append",
                        help="Directory passed to main.py --record-dir (repeatable)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-name", default="trajectories.jsonl")
    parser.add_argument("--format", choices=["swift", "llamafactory"], default="swift")
    parser.add_argument("--app", action="append",
                        help="Keep only episodes that visited this app (current_app name, repeatable)")
    args = parser.parse_args()

    episode_files = sorted(
        f for d in args.record_dir for f in glob.glob(os.path.join(d, "episodes", "*", "episode.json"))
    )
    if not episode_files:
        sys.exit(f"No episodes found under {args.record_dir}")

    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)
    out_path = os.path.join(args.output_dir, args.output_name)
    stats: Counter = Counter()
    with open(out_path, "w", encoding="utf-8") as out:
        for path in episode_files:
            with open(path, encoding="utf-8") as f:
                episode = json.load(f)
            for s in build_samples(episode, os.path.dirname(path), args, stats):
                out.write(json.dumps(s, ensure_ascii=False) + "\n")

    if args.format == "llamafactory":
        info_path = os.path.join(args.output_dir, "dataset_info.json")
        info = {}
        if os.path.exists(info_path):
            with open(info_path, encoding="utf-8") as f:
                info = json.load(f)
        info[os.path.splitext(args.output_name)[0]] = {
            "file_name": args.output_name,
            "formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {
                "role_tag": "role",
                "content_tag": "content",
                "user_tag": "user",
                "assistant_tag": "assistant",
                "system_tag": "system",
            },
        }
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"Read {len(episode_files)} episodes, wrote {out_path}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
