#!/usr/bin/env python3
"""
Convert the AndroidControl dataset into multimodal SFT data for
LLaMA-Factory / ms-swift, matching Open-AutoGLM's prompt and action format.

Each step of each episode becomes one training sample whose message layout
mirrors exactly what PhoneAgent sends at inference time (see phone_agent/agent.py):

    system:    get_system_prompt(lang)
    user:      <image>{goal}\\n\\n{"current_app": ...}                 (step 0)
    assistant: <think>...</think><answer>do(action=...)</answer>
    user:      ** Screen Info **\\n\\n{"current_app": ...}            (history: image removed)
    assistant: ...
    user:      <image>** Screen Info **\\n\\n{"current_app": ...}     (current step: with image)
    assistant: <think>...</think><answer>...</answer>                (training target)

Only the current step carries a screenshot, as in agent.py where images are
stripped from earlier turns. Coordinates are converted to the 0-999 relative
system used by the action handler.

Dataset download (TFRecord, GZIP, ~47GB):
    gsutil -m cp -r gs://gresearch/android_control/ ./android_control
    # android_control-000XX-of-00020 and splits.json

Usage:
    python scripts/convert_android_control.py \\
        --input "./android_control/android_control-*" \\
        --splits ./android_control/splits.json --split train \\
        --output-dir ./data/android_control_sft --lang en [--relative-paths]

Image paths in the JSONL are absolute by default; with --relative-paths they are
relative to --output-dir (LLaMA-Factory resolves them against dataset_dir).

No TensorFlow required: TFRecord and tf.train.Example are decoded directly.
"""

import argparse
import glob
import gzip
import json
import os
import re
import struct
import sys
from collections import Counter
from typing import Any, Iterator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phone_agent.config import APP_PACKAGES, get_system_prompt  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal TFRecord + tf.train.Example decoding
# ---------------------------------------------------------------------------


def read_tfrecord(path: str) -> Iterator[bytes]:
    """Yield raw records from a (possibly GZIP-compressed) TFRecord file."""
    with open(path, "rb") as f:
        is_gzip = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gzip else open
    with opener(path, "rb") as f:
        while True:
            header = f.read(12)  # uint64 length + uint32 length crc
            if not header:
                return
            if len(header) < 12:
                raise ValueError(f"Truncated TFRecord header in {path}")
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            f.read(4)  # data crc
            if len(data) < length:
                raise ValueError(f"Truncated TFRecord record in {path}")
            yield data


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _iter_fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    """Yield (field_number, wire_type, value) for a serialized protobuf message."""
    pos, end = 0, len(buf)
    while pos < end:
        key, pos = _read_varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _read_varint(buf, pos)
        elif wire == 1:
            value, pos = buf[pos : pos + 8], pos + 8
        elif wire == 2:
            length, pos = _read_varint(buf, pos)
            value, pos = buf[pos : pos + length], pos + length
        elif wire == 5:
            value, pos = buf[pos : pos + 4], pos + 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield field, wire, value


def _to_int64(v: int) -> int:
    return v - (1 << 64) if v >= 1 << 63 else v


def _parse_feature(buf: bytes) -> list:
    """Parse a tf.train.Feature (bytes_list=1, float_list=2, int64_list=3)."""
    for kind, _, payload in _iter_fields(buf):
        values: list = []
        for _, wire, v in _iter_fields(payload):
            if kind == 1:
                values.append(v)
            elif kind == 2:
                if wire == 2:  # packed
                    values.extend(struct.unpack(f"<{len(v) // 4}f", v))
                else:
                    values.append(struct.unpack("<f", v)[0])
            elif kind == 3:
                if wire == 2:  # packed
                    p = 0
                    while p < len(v):
                        x, p = _read_varint(v, p)
                        values.append(_to_int64(x))
                else:
                    values.append(_to_int64(v))
        return values
    return []


def parse_example(buf: bytes) -> dict[str, list]:
    """Parse a serialized tf.train.Example into {feature_name: [values]}."""
    features: dict[str, list] = {}
    for field, _, features_buf in _iter_fields(buf):
        if field != 1:
            continue
        for entry_field, _, entry in _iter_fields(features_buf):
            if entry_field != 1:
                continue
            key, value = None, b""
            for f, _, v in _iter_fields(entry):     
                if f == 1:
                    key = v.decode("utf-8")
                elif f == 2:
                    value = v
            if key is not None:
                features[key] = _parse_feature(value)
    return features


# ---------------------------------------------------------------------------
# current_app extraction
# ---------------------------------------------------------------------------

# Packages that appear in the accessibility tree but are never the "current app".
_IGNORED_PACKAGES = (
    "com.android.systemui",
    "com.google.android.inputmethod",
    "com.android.inputmethod",
    "com.google.android.apps.inputmethod",
)
_PACKAGE_RE = re.compile(rb"((?:[a-z][a-z0-9_]*\.){2,}[A-Za-z0-9_]+)")


def detect_package(a11y_tree: bytes) -> str | None:
    """
    Guess the foreground package from a serialized AndroidAccessibilityForest.

    Every node stores its package_name, so the foreground app's package is the
    most frequent package-like string once the status bar and IME are excluded.
    """
    counts = Counter(
        m.decode("ascii", "ignore") for m in _PACKAGE_RE.findall(a11y_tree)
    )
    for pkg, _ in counts.most_common():
        if pkg.startswith(_IGNORED_PACKAGES) or pkg.startswith("android."):
            continue
        # Skip class names like android.widget.TextView / view ids like com.x:id/y
        if pkg.split(".")[-1][:1].isupper():
            continue
        return pkg
    return None


def package_to_app_name(pkg: str | None, app_map: dict[str, str]) -> str:
    if pkg is None:
        return "Unknown"
    if "launcher" in pkg.lower():
        return "System Home"  # same convention as adb/device.py get_current_app
    return app_map.get(pkg, pkg)


def _norm_name(name: str) -> str:
    """Case/space/punctuation-insensitive key: 'Google-Maps' == 'google maps'."""
    return re.sub(r"[\s\-_.'’]+", "", name).lower()


# _norm_name(key) -> APP_PACKAGES key, first key in dict order winning.
_KEY_BY_NORM: dict[str, str] = {}
for _k in APP_PACKAGES:
    _KEY_BY_NORM.setdefault(_norm_name(_k), _k)


def normalize_launch_name(
    raw: str, next_pkg: str | None, app_map: dict[str, str]
) -> tuple[str, str]:
    """
    Map an AndroidControl open_app name onto a name launch_app() accepts
    (a key of APP_PACKAGES). Returns (name, how):
      exact    raw is already an APP_PACKAGES key
      name     same name up to case/spaces/punctuation ("google maps" -> "GoogleMaps")
      package  the app that came up on the next screenshot is in APP_PACKAGES
               ("Maps" -> "GoogleMaps" via com.google.android.apps.maps); the
               name is the same one current_app shows for that package
      unmapped no match: raw is kept, and launch_app will not find it
    """
    if raw in APP_PACKAGES:
        return raw, "exact"
    key = _KEY_BY_NORM.get(_norm_name(raw))
    if key is not None:
        return key, "name"
    if next_pkg is not None:
        name = app_map.get(next_pkg)
        # The next screen is not always the requested app (e.g. "Zoom" not
        # installed -> Chrome opens), so also require a shared word of 3+ chars:
        # "Maps" ~ GoogleMaps, "Keep Notes" ~ GoogleKeep, but not "Zoom" ~ Chrome.
        if name is not None and name in APP_PACKAGES:
            target = _norm_name(name) + " " + next_pkg.lower()
            words = [w for w in re.findall(r"[a-z0-9]+", raw.lower()) if len(w) >= 3]
            if any(w in target for w in words):
                return name, "package"
    return raw, "unmapped"


# ---------------------------------------------------------------------------
# Action conversion
# ---------------------------------------------------------------------------


def _q(s: str) -> str:
    """Quote a string so ast.literal_eval in parse_action reads it back."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _rel(v: float, size: int) -> int:
    """Pixel -> 0-999 relative coordinate (inverse of handler's x/1000*width)."""
    return max(0, min(999, round(v / size * 1000)))


# "scroll down" = reveal content below = finger swipes upward.
_SCROLL_SWIPES = {
    "down": ([500, 750], [500, 250]),
    "up": ([500, 250], [500, 750]),
    "right": ([750, 500], [250, 500]),
    "left": ([250, 500], [750, 500]),
}


def convert_action(
    action: dict[str, Any], width: int, height: int, invert_scroll: bool
) -> str | None:
    """Convert one AndroidControl action dict to Open-AutoGLM action syntax."""
    t = action.get("action_type")
    if t in ("click", "long_press"):
        x, y = _rel(action["x"], width), _rel(action["y"], height)
        name = "Tap" if t == "click" else "Long Press"
        return f'do(action="{name}", element=[{x},{y}])'
    if t == "scroll":
        start, end = _SCROLL_SWIPES[action["direction"]]
        if invert_scroll:
            start, end = end, start
        return f'do(action="Swipe", start={start}, end={end})'
    if t == "input_text":
        # parse_action slices Type text raw (no unescaping), so don't escape it.
        text = action["text"].replace("\n", " ")
        return f'do(action="Type", text="{text}")'
    if t == "open_app":
        return f'do(action="Launch", app={_q(action["app_name"])})'
    if t == "navigate_back":
        return 'do(action="Back")'
    if t == "navigate_home":
        return 'do(action="Home")'
    if t == "wait":
        return 'do(action="Wait", duration="2 seconds")'
    return None


# ---------------------------------------------------------------------------
# Episode -> samples
# ---------------------------------------------------------------------------

FINISH_MESSAGE = {"cn": "任务已完成", "en": "Task completed"}

_DATE_LINE_PREFIXES = ("The current date:", "今天的日期是:")


def system_prompt_without_date(lang: str) -> str:
    """
    The system prompt minus its first-line date, which prompts_*.py fill in at
    import time: baked into training data it would be the conversion day, the
    same for every sample and unrelated to when the screenshots were taken.
    """
    prompt = get_system_prompt(lang)
    first, _, rest = prompt.partition("\n")
    if first.startswith(_DATE_LINE_PREFIXES):
        return rest
    return prompt


def _decode(v: Any) -> str:
    return v.decode("utf-8") if isinstance(v, bytes) else str(v)


def episode_to_samples(
    ep: dict[str, list], args: argparse.Namespace, app_map: dict, think_overrides: dict
) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    episode_id = int(ep["episode_id"][0])
    goal = _decode(ep["goal"][0]).strip()
    screenshots = ep["screenshots"]
    widths, heights = ep["screenshot_widths"], ep["screenshot_heights"]
    actions = [json.loads(_decode(a)) for a in ep.get("actions", [])]
    instructions = [_decode(s).strip() for s in ep.get("step_instructions", [])]
    a11y_trees = ep.get("accessibility_trees", [])

    if not actions:
        # A few episodes (e.g. 13538) hold a single screenshot and no actions /
        # step_instructions features at all. A lone finish() on the start screen
        # would teach the model to quit immediately, so drop them.
        stats["skipped_episodes:no_actions"] += 1
        return [], stats

    # Foreground package of each screenshot (for current_app and Launch names).
    pkgs = [detect_package(t) for t in a11y_trees] if a11y_trees else []

    steps: list[tuple[int, str, str]] = []  # (screenshot index, think, action)
    for i, action in enumerate(actions):
        if action.get("action_type") == "open_app" and args.launch_names == "normalize":
            next_pkg = pkgs[i + 1] if i + 1 < len(pkgs) else None
            name, how = normalize_launch_name(action["app_name"], next_pkg, app_map)
            stats[f"launch:{how}"] += 1
            action = {**action, "app_name": name}
        converted = convert_action(action, widths[i], heights[i], args.invert_scroll)
        if converted is None:
            stats[f"skipped_action:{action.get('action_type')}"] += 1
            # Can't drop a middle step without breaking the history: drop the episode.
            stats["skipped_episodes"] += 1
            return [], stats
        think = instructions[i] if args.think == "instruction" and i < len(instructions) else ""
        steps.append((i, think, converted))
    if args.add_finish and len(screenshots) > len(actions):
        steps.append((len(actions), "", f"finish(message={_q(FINISH_MESSAGE[args.lang])})"))

    for k, (idx, think, act) in enumerate(steps):
        key = (episode_id, k)
        if key in think_overrides:
            steps[k] = (idx, think_overrides[key], act)

    if args.current_app == "a11y" and pkgs:
        apps = [package_to_app_name(p, app_map) for p in pkgs]
    else:
        apps = ["Unknown"] * len(screenshots)

    image_dir = os.path.join(args.output_dir, "images")
    system = system_prompt_without_date(args.lang)
    history: list[dict] = []
    samples = []
    for k, (idx, think, act) in enumerate(steps):
        screen_info = json.dumps({"current_app": apps[idx]}, ensure_ascii=False)
        text = f"{goal}\n\n{screen_info}" if k == 0 else f"** Screen Info **\n\n{screen_info}"

        image_name = f"{episode_id}_{idx}.png"
        image_path = os.path.abspath(os.path.join(image_dir, image_name))
        if not os.path.exists(image_path):
            with open(image_path, "wb") as f:
                f.write(screenshots[idx])
        # Relative to --output-dir (LLaMA-Factory resolves it against dataset_dir).
        image_ref = f"images/{image_name}" if args.relative_paths else image_path

        answer = f"<think>{think}</think><answer>{act}</answer>"
        messages = (
            [{"role": "system", "content": system}]
            + history
            + [
                {"role": "user", "content": "<image>" + text},
                {"role": "assistant", "content": answer},
            ]
        )
        samples.append(
            {
                "messages": messages,
                "images": [image_ref],
                "episode_id": episode_id,
                "step": k,
            }
        )
        if args.format == "swift":
            # ms-swift: only the last assistant turn contributes to the loss.
            history = history + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": answer, "loss": False},
            ]
        else:
            history = history + [
                {"role": "user", "content": text},
                {"role": "assistant", "content": answer},
            ]
        stats["samples"] += 1
        m = re.match(r'do\(action="([^"]+)"', act)
        stats[f"action:{m.group(1) if m else 'finish'}"] += 1

    stats["episodes"] += 1
    return samples, stats


def load_think_overrides(path: str | None) -> dict[tuple[int, int], str]:
    """JSONL lines of {"episode_id": int, "step": int, "think": str}."""
    if not path:
        return {}
    overrides = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                overrides[(int(row["episode_id"]), int(row["step"]))] = row["think"]
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert AndroidControl TFRecords to Open-AutoGLM SFT data"
    )
    parser.add_argument("--input", required=True, help="TFRecord glob, e.g. './android_control/android_control-*'")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--splits", help="splits.json from the dataset; filters episodes by --split")
    parser.add_argument("--split", default="train", help="Split name in splits.json (default: train)")
    parser.add_argument("--format", choices=["llamafactory", "swift"], default="llamafactory")
    parser.add_argument("--lang", choices=["cn", "en"], default="en", help="System prompt language (default: en)")
    parser.add_argument(
        "--think",
        choices=["instruction", "empty"],
        default="instruction",
        help="Fill <think> with AndroidControl step_instructions, or leave empty",
    )
    parser.add_argument("--think-file", help="Optional JSONL overriding <think> per (episode_id, step)")
    parser.add_argument(
        "--current-app",
        choices=["a11y", "none"],
        default="a11y",
        help="Derive current_app from the accessibility tree, or always 'Unknown'",
    )
    parser.add_argument(
        "--launch-names",
        choices=["normalize", "raw"],
        default="normalize",
        help="Rewrite open_app names to APP_PACKAGES keys where a match is found (by name, or by "
        "the package on the next screenshot), or keep the dataset's names as-is",
    )
    parser.add_argument("--app-map", help="Optional JSON {package_name: app_name} added to APP_PACKAGES")
    parser.add_argument("--no-finish", dest="add_finish", action="store_false", help="Don't append a finish() step on the final screenshot")
    parser.add_argument("--invert-scroll", action="store_true", help="Flip the scroll->swipe direction mapping")
    parser.add_argument(
        "--relative-paths",
        action="store_true",
        help="Write image paths relative to --output-dir (e.g. images/123_0.png) instead of absolute "
        "paths, so the dataset can be moved or mounted anywhere. LLaMA-Factory resolves them against "
        "dataset_dir; for ms-swift, launch training from --output-dir",
    )
    parser.add_argument("--max-episodes", type=int, help="Stop after N episodes (for quick tests)")
    args = parser.parse_args()

    files = sorted(glob.glob(args.input))
    if not files:
        sys.exit(f"No files match {args.input!r}")

    wanted: set[int] | None = None
    if args.splits:
        with open(args.splits, encoding="utf-8") as f:
            splits = json.load(f)
        if args.split not in splits:
            sys.exit(f"Split {args.split!r} not in {args.splits}: {list(splits)}")
        wanted = {int(e) for e in splits[args.split]}

    app_map = {pkg: name for name, pkg in reversed(list(APP_PACKAGES.items()))}
    if args.app_map:
        with open(args.app_map, encoding="utf-8") as f:
            app_map.update(json.load(f))
    think_overrides = load_think_overrides(args.think_file)

    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)
    out_name = f"android_control_{args.split}.jsonl"
    out_path = os.path.join(args.output_dir, out_name)

    # "actions" is not required: action-less episodes are skipped in episode_to_samples.
    required = {"episode_id", "goal", "screenshots", "screenshot_widths", "screenshot_heights"}
    total: Counter = Counter()
    done = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for path in files:
            for record in read_tfrecord(path):
                ep = parse_example(record)
                missing = required - ep.keys()
                if missing:
                    sys.exit(f"Record in {path} missing features {sorted(missing)}; has {sorted(ep)}")
                if wanted is not None and int(ep["episode_id"][0]) not in wanted:
                    continue
                samples, stats = episode_to_samples(ep, args, app_map, think_overrides)
                total.update(stats)
                for s in samples:
                    out.write(json.dumps(s, ensure_ascii=False) + "\n")
                done += 1
                if done % 500 == 0:
                    print(f"{done} episodes, {total['samples']} samples ...", flush=True)
                if args.max_episodes and done >= args.max_episodes:
                    break
            if args.max_episodes and done >= args.max_episodes:
                break

    if args.format == "llamafactory":
        info_path = os.path.join(args.output_dir, "dataset_info.json")
        info = {}
        if os.path.exists(info_path):
            with open(info_path, encoding="utf-8") as f:
                info = json.load(f)
        info[f"android_control_{args.split}"] = {
            "file_name": out_name,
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

    print(f"\nWrote {out_path}")
    for k, v in sorted(total.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
