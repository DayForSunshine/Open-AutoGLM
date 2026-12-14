#!/usr/bin/env python3
"""
Print the raw contents of one AndroidControl episode, step by step.

Shows every original field (goal, step_instructions, action JSON, screenshot
size, accessibility-tree package) next to what convert_android_control.py would
turn the action into, so the raw data and the conversion can be compared.

Each shard (android_control-000xx-of-00020) holds many episodes, one
tf.train.Example per TFRecord record.

Examples:
    # First episode of shard 0
    python scripts/dump_android_control_episode.py \
        --input /media/prince/data6/datasets/android_control/android_control-00000-of-00020

    # The 3rd episode (0-based index 2), also saving its screenshots
    python scripts/dump_android_control_episode.py --input <shard> --index 2 --save-dir /tmp/ep

    # A specific episode_id (scans the shard until found)
    python scripts/dump_android_control_episode.py --input <shard> --episode-id 10403

    # Count the episodes in a shard (reads the whole ~2.5GB file)
    python scripts/dump_android_control_episode.py --input <shard> --count
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from convert_android_control import (  # noqa: E402
    _decode,
    convert_action,
    detect_package,
    parse_example,
    read_tfrecord,
)


def load_splits(dataset_dir: str) -> dict[int, list[str]]:
    """episode_id -> split names from splits.json / test_subsplits.json."""
    tags: dict[int, list[str]] = {}
    for name in ("splits.json", "test_subsplits.json"):
        path = os.path.join(dataset_dir, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for split, ids in json.load(f).items():
                for i in ids:
                    tags.setdefault(int(i), []).append(split)
    return tags


def find_episode(path: str, index: int | None, episode_id: int | None):
    for i, record in enumerate(read_tfrecord(path)):
        if episode_id is None and i != index:
            continue
        ep = parse_example(record)
        if episode_id is None or int(ep["episode_id"][0]) == episode_id:
            return i, ep
    return None, None


def dump(ep: dict, record_index: int, splits: dict, save_dir: str | None) -> None:
    episode_id = int(ep["episode_id"][0])
    screenshots = ep["screenshots"]
    widths, heights = ep["screenshot_widths"], ep["screenshot_heights"]
    actions = [json.loads(_decode(a)) for a in ep.get("actions", [])]
    instructions = [_decode(s) for s in ep.get("step_instructions", [])]
    trees = ep.get("accessibility_trees", [])

    print("=" * 80)
    print(f"record index in shard : {record_index}")
    print(f"episode_id            : {episode_id}")
    print(f"split                 : {', '.join(splits.get(episode_id, ['?']))}")
    print(f"goal                  : {_decode(ep['goal'][0])}")
    print(
        f"counts                : screenshots={len(screenshots)} actions={len(actions)} "
        f"step_instructions={len(instructions)} accessibility_trees={len(trees)}"
    )
    print(f"all feature keys      : {sorted(ep)}")
    print("=" * 80)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i in range(len(screenshots)):
        w, h = int(widths[i]), int(heights[i])
        pkg = detect_package(trees[i]) if i < len(trees) else None
        print(f"\n--- observation {i} ---")
        print(f"  screenshot   : {w}x{h}, {len(screenshots[i])} bytes PNG")
        if i < len(trees):
            print(f"  a11y tree    : {len(trees[i])} bytes, detected package = {pkg}")
        if save_dir:
            img = os.path.join(save_dir, f"{episode_id}_{i}.png")
            with open(img, "wb") as f:
                f.write(screenshots[i])
            print(f"  saved        : {img}")
        if i < len(actions):
            a = actions[i]
            print(f"  step_instr   : {instructions[i] if i < len(instructions) else ''}")
            print(f"  raw action   : {json.dumps(a, ensure_ascii=False)}")
            print(f"  converted    : {convert_action(a, w, h, invert_scroll=False)}")
        else:
            print("  (final observation, no action after it)")


def main() -> None:
    p = argparse.ArgumentParser(description="Dump one raw AndroidControl episode")
    p.add_argument("--input", required=True, help="Path to one TFRecord shard")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--index", type=int, default=0, help="0-based record index in the shard")
    g.add_argument("--episode-id", type=int, help="Find this episode_id in the shard")
    g.add_argument("--count", action="store_true", help="Only count episodes in the shard")
    p.add_argument("--save-dir", help="Also write the episode's screenshots here")
    args = p.parse_args()

    if args.count:
        n = sum(1 for _ in read_tfrecord(args.input))
        print(f"{args.input}: {n} episodes")
        return

    idx, ep = find_episode(args.input, args.index, args.episode_id)
    if ep is None:
        target = f"episode_id {args.episode_id}" if args.episode_id is not None else f"index {args.index}"
        sys.exit(f"{target} not found in {args.input}")
    dump(ep, idx, load_splits(os.path.dirname(os.path.abspath(args.input))), args.save_dir)


if __name__ == "__main__":
    main()
