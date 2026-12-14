#!/usr/bin/env python3
"""
Click on a screenshot to get an action with 0-999 relative coordinates, e.g.
    do(action="Tap", element=[330,905])
for correcting recorded trajectories (see scripts/export_trajectories.py).

Usage:
    # A recorded step: shows the model's original point in red, and with
    # --write saves your action as the step's corrected_action.
    python scripts/pick_point.py <episode dir> --step 5 [--write]

    # Any screenshot
    python scripts/pick_point.py screenshot.png

Options:
    --action Tap | "Long Press" | "Double Tap" | Swipe   (Swipe: click start, then end)
    --thinking "..."   also save corrected_thinking (with --write)

Keys: Enter = save (with --write) and quit, r = clear clicks, q / Esc = quit.
The action is printed to the terminal and copied to the clipboard on every click.
"""

import argparse
import json
import os
import sys
import tkinter as tk

from PIL import Image, ImageTk

POINT_ACTIONS = ("Tap", "Long Press", "Double Tap")


def to_rel(v: float, size: int) -> int:
    """Pixel -> 0-999 relative coordinate (inverse of the handler's x/1000*width)."""
    return max(0, min(999, round(v / size * 1000)))


def load_target(args: argparse.Namespace):
    """Return (image path, episode.json path or None, step dict or None)."""
    if os.path.isdir(args.path):
        ep_path = os.path.join(args.path, "episode.json")
        if not os.path.exists(ep_path):
            sys.exit(f"No episode.json in {args.path}")
        if args.step is None:
            sys.exit("--step is required for an episode directory")
        with open(ep_path, encoding="utf-8") as f:
            episode = json.load(f)
        steps = {s["index"]: s for s in episode["steps"]}
        step = steps.get(args.step)
        if step is None:
            sys.exit(f"Step {args.step} not found; episode has steps 0..{len(episode['steps']) - 1}")
        if not step.get("image"):
            sys.exit(f"Step {args.step} has no screenshot (sensitive or failed capture)")
        return os.path.join(args.path, step["image"]), ep_path, step
    if args.write:
        sys.exit("--write needs an episode directory and --step")
    return args.path, None, None


def save_correction(ep_path: str, index: int, action: str, thinking: str | None) -> None:
    with open(ep_path, encoding="utf-8") as f:
        episode = json.load(f)
    for step in episode["steps"]:
        if step["index"] == index:
            step["corrected_action"] = action
            if thinking:
                step["corrected_thinking"] = thinking
    tmp = ep_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(episode, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, ep_path)
    print(f"Saved corrected_action to step {index} in {ep_path}")
    if episode.get("label") != "success":
        print("Episode will be exported up to this step (label is not 'success').")


class Picker:
    def __init__(self, image_path: str, args: argparse.Namespace, ep_path, step):
        self.args, self.ep_path, self.step = args, ep_path, step
        self.image = Image.open(image_path)
        self.w, self.h = self.image.size
        self.points: list[tuple[int, int]] = []
        self.action: str | None = None

        self.root = tk.Tk()
        title = f"{os.path.basename(image_path)} — {args.action}"
        if step is not None:
            title += f" — step {step['index']}"
        self.root.title(title)

        max_h = int(self.root.winfo_screenheight() * 0.85)
        self.scale = min(1.0, max_h / self.h)
        shown = self.image.resize((int(self.w * self.scale), int(self.h * self.scale)))
        self.photo = ImageTk.PhotoImage(shown)

        self.canvas = tk.Canvas(self.root, width=shown.width, height=shown.height, cursor="crosshair")
        self.canvas.pack()
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.status = tk.Label(self.root, anchor="w", justify="left", font=("monospace", 10))
        self.status.pack(fill="x")

        self.draw_original()
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Return>", self.on_enter)
        self.root.bind("r", lambda e: self.reset())
        self.root.bind("q", lambda e: self.root.destroy())
        self.root.bind("<Escape>", lambda e: self.root.destroy())
        self.update_status()

    def to_screen(self, rel: list[int]) -> tuple[float, float]:
        return rel[0] / 1000 * self.w * self.scale, rel[1] / 1000 * self.h * self.scale

    def mark(self, x: float, y: float, color: str, tag: str) -> None:
        r = 9
        self.canvas.create_oval(x - r, y - r, x + r, y + r, outline=color, width=3, tags=tag)
        self.canvas.create_line(x - r - 5, y, x + r + 5, y, fill=color, width=1, tags=tag)
        self.canvas.create_line(x, y - r - 5, x, y + r + 5, fill=color, width=1, tags=tag)

    def draw_original(self) -> None:
        """Show where the model's recorded action pointed, in red."""
        parsed = (self.step or {}).get("parsed_action") or {}
        for key in ("element", "start", "end"):
            value = parsed.get(key)
            if isinstance(value, list) and len(value) == 2:
                self.mark(*self.to_screen(value), "red", "orig")
        if parsed.get("start") and parsed.get("end"):
            self.canvas.create_line(*self.to_screen(parsed["start"]), *self.to_screen(parsed["end"]),
                                    fill="red", width=2, arrow="last", tags="orig")

    def on_click(self, event) -> None:
        rel = (to_rel(event.x / self.scale, self.w), to_rel(event.y / self.scale, self.h))
        need = 2 if self.args.action == "Swipe" else 1
        if len(self.points) >= need:
            self.reset()
        self.points.append(rel)
        self.mark(event.x, event.y, "lime", "pick")
        if len(self.points) == 2:
            self.canvas.create_line(*self.to_screen(list(self.points[0])), event.x, event.y,
                                    fill="lime", width=2, arrow="last", tags="pick")
        if len(self.points) == need:
            if self.args.action == "Swipe":
                (x1, y1), (x2, y2) = self.points
                self.action = f'do(action="Swipe", start=[{x1},{y1}], end=[{x2},{y2}])'
            else:
                x, y = self.points[0]
                self.action = f'do(action="{self.args.action}", element=[{x},{y}])'
            print(self.action, flush=True)
            self.root.clipboard_clear()
            self.root.clipboard_append(self.action)
        self.update_status()

    def reset(self) -> None:
        self.points = []
        self.action = None
        self.canvas.delete("pick")
        self.update_status()

    def on_enter(self, _event) -> None:
        if self.action and self.args.write:
            save_correction(self.ep_path, self.step["index"], self.action, self.args.thinking)
        self.root.destroy()

    def update_status(self) -> None:
        lines = []
        if self.step is not None:
            lines.append(f"model:  {self.step.get('action')}   (red)")
        if self.action:
            lines.append(f"picked: {self.action}   (green, copied)")
        elif self.args.action == "Swipe":
            lines.append("click the swipe start, then the end" if not self.points else "now click the end")
        else:
            lines.append("click the target")
        enter = "Enter = save & quit" if self.args.write else "Enter / q = quit"
        lines.append(f"{enter}   r = clear   image {self.w}x{self.h}")
        self.status.config(text="\n".join(lines))

    def run(self) -> str | None:
        self.root.mainloop()
        return self.action


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick a point on a screenshot -> relative-coordinate action")
    parser.add_argument("path", help="Episode directory (with --step) or an image file")
    parser.add_argument("--step", type=int, help="Step index in the episode")
    parser.add_argument("--action", default="Tap", choices=POINT_ACTIONS + ("Swipe",))
    parser.add_argument("--write", action="store_true",
                        help="Save the picked action as corrected_action in episode.json (on Enter)")
    parser.add_argument("--thinking", help="Also save this text as corrected_thinking (with --write)")
    args = parser.parse_args()

    image_path, ep_path, step = load_target(args)
    Picker(image_path, args, ep_path, step).run()


if __name__ == "__main__":
    main()
