#!/usr/bin/env python3
"""
Draw the converted actions of an SFT JSONL onto their screenshots, to check
that coordinates land on the right UI element.

Reads the output of convert_android_control.py (llamafactory or swift format).
For each sample, the last assistant turn's action is drawn on the sample's
image using the same 0-999 -> pixel mapping as phone_agent/actions/handler.py:
    Tap / Long Press / Double Tap : circle + crosshair at element
    Swipe                         : arrow from start to end
    other actions                 : only the caption
A caption with goal, step, <think> and the action is drawn at the top.

Examples:
    python scripts/visualize_actions.py \
        --jsonl /media/prince/data6/datasets/ac_sft_test/android_control_train.jsonl \
        --out-dir /media/prince/data6/datasets/ac_sft_test/vis

    # Only one episode, only taps
    python scripts/visualize_actions.py --jsonl <jsonl> --out-dir <dir> --episode-id 0 --only-tap
"""

import argparse
import json
import os
import re
import textwrap

from PIL import Image, ImageDraw, ImageFont

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
_ACTION_RE = re.compile(r'do\(action="([^"]+)"')
_POINT_RE = re.compile(r"(element|start|end)=\[(\d+),\s*(\d+)\]")

_TAP_ACTIONS = ("Tap", "Long Press", "Double Tap")
_COLORS = {"Tap": (255, 0, 0), "Long Press": (255, 140, 0), "Double Tap": (200, 0, 200), "Swipe": (0, 160, 255)}

_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def load_font(size: int) -> ImageFont.ImageFont:
    for path in _FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size=size)


def to_pixel(x: int, y: int, w: int, h: int) -> tuple[int, int]:
    """Same mapping as ActionHandler: relative 0-999 -> pixels."""
    return int(x / 1000 * w), int(y / 1000 * h)


def draw_arrow(d: ImageDraw.ImageDraw, p0, p1, color, width: int) -> None:
    d.line([p0, p1], fill=color, width=width)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    norm = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / norm, dy / norm
    size = width * 6
    left = (p1[0] - ux * size - uy * size / 2, p1[1] - uy * size + ux * size / 2)
    right = (p1[0] - ux * size + uy * size / 2, p1[1] - uy * size - ux * size / 2)
    d.polygon([p1, left, right], fill=color)


def draw_caption(img: Image.Image, lines: list[str], font, pad: int) -> Image.Image:
    """Put a black caption band above the screenshot."""
    w = img.width
    char_w = max(font.getlength("M"), 1)
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, width=max(int((w - 2 * pad) / char_w * 1.6), 10)) or [""])
    line_h = int(font.size * 1.3)
    band_h = pad * 2 + line_h * len(wrapped)
    out = Image.new("RGB", (w, img.height + band_h), (0, 0, 0))
    out.paste(img, (0, band_h))
    d = ImageDraw.Draw(out)
    for i, line in enumerate(wrapped):
        d.text((pad, pad + i * line_h), line, fill=(255, 255, 255), font=font)
    return out


def goal_of(messages: list[dict]) -> str:
    """The goal is the text before the screen info in the first user turn."""
    for m in messages:
        if m["role"] == "user":
            return m["content"].replace("<image>", "").split("\n\n")[0].strip()
    return ""


def visualize(sample: dict, image_path: str, out_path: str) -> str:
    answer = sample["messages"][-1]["content"]
    act_m = _ANSWER_RE.search(answer)
    act = act_m.group(1).strip() if act_m else answer
    think_m = _THINK_RE.search(answer)
    think = think_m.group(1).strip() if think_m else ""
    name_m = _ACTION_RE.search(act)
    name = name_m.group(1) if name_m else "finish"

    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    d = ImageDraw.Draw(img)
    lw = max(w // 200, 3)
    points = {k: to_pixel(int(x), int(y), w, h) for k, x, y in _POINT_RE.findall(act)}
    color = _COLORS.get(name, (0, 200, 0))

    if name in _TAP_ACTIONS and "element" in points:
        x, y = points["element"]
        r = max(w // 25, 20)
        d.ellipse([x - r, y - r, x + r, y + r], outline=color, width=lw)
        d.line([x - r * 1.6, y, x + r * 1.6, y], fill=color, width=lw // 2 + 1)
        d.line([x, y - r * 1.6, x, y + r * 1.6], fill=color, width=lw // 2 + 1)
        d.ellipse([x - lw, y - lw, x + lw, y + lw], fill=color)
    elif name == "Swipe" and "start" in points and "end" in points:
        d.ellipse([points["start"][0] - lw * 3, points["start"][1] - lw * 3,
                   points["start"][0] + lw * 3, points["start"][1] + lw * 3], fill=color)
        draw_arrow(d, points["start"], points["end"], color, lw)

    font = load_font(max(w // 40, 14))
    caption = [
        f"goal: {goal_of(sample['messages'])}",
        f"episode {sample.get('episode_id', '?')}  step {sample.get('step', '?')}  ({w}x{h})",
        f"think: {think}",
        f"action: {act}",
    ]
    if points:
        caption.append("pixels: " + ", ".join(f"{k}=({x},{y})" for k, (x, y) in points.items()))
    draw_caption(img, caption, font, pad=max(w // 60, 8)).save(out_path)
    return name


def main() -> None:
    p = argparse.ArgumentParser(description="Draw converted actions onto screenshots")
    p.add_argument("--jsonl", required=True, help="JSONL written by convert_android_control.py")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--image-root", help="Base dir for relative image paths (default: the JSONL's dir)")
    p.add_argument("--episode-id", type=int, action="append", help="Only these episodes (repeatable)")
    p.add_argument("--only-tap", action="store_true", help="Only Tap / Long Press / Double Tap samples")
    p.add_argument("--limit", type=int, help="Stop after N images")
    args = p.parse_args()

    root = args.image_root or os.path.dirname(os.path.abspath(args.jsonl))
    os.makedirs(args.out_dir, exist_ok=True)
    written = 0
    with open(args.jsonl, encoding="utf-8") as f:
        for line in f:
            sample = json.loads(line)
            if args.episode_id and sample.get("episode_id") not in args.episode_id:
                continue
            act = sample["messages"][-1]["content"]
            name_m = _ACTION_RE.search(act)
            if args.only_tap and not (name_m and name_m.group(1) in _TAP_ACTIONS):
                continue
            image = sample["images"][-1]
            image_path = image if os.path.isabs(image) else os.path.join(root, image)
            out_name = f"{sample.get('episode_id', 'x')}_step{sample.get('step', written):02d}.png"
            visualize(sample, image_path, os.path.join(args.out_dir, out_name))
            written += 1
            if args.limit and written >= args.limit:
                break
    print(f"Wrote {written} images to {args.out_dir}")


if __name__ == "__main__":
    main()
