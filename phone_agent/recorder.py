"""Record agent trajectories for building fine-tuning data.

Each task run becomes one episode directory:

    <record_dir>/episodes/<episode_id>/
        episode.json         task, system prompt, every step, outcome, label
        images/step_000.png  screenshot the model saw at that step

episode.json is rewritten after every step, so an interrupted run still leaves
the steps recorded so far. Each step stores exactly the text the agent put into
its context (user text and the assistant's <think>/<answer> pair), so
scripts/export_trajectories.py can rebuild training samples that match what
the model sees at inference time.

Fields meant to be edited by hand when reviewing (see export_trajectories.py):
    episode["label"]                 "success" | "fail" | null
    episode["note"]                  free text
    step["corrected_thinking"]       replacement <think> text for this step
    step["corrected_action"]         replacement <answer> text for this step
    step["exclude"]                  true: never use this step as a training target
"""

import base64
import json
import os
import time
import uuid
from datetime import datetime
from typing import Any


class TrajectoryRecorder:
    """Writes one episode directory per task run under ``root_dir/episodes``."""

    def __init__(self, root_dir: str, meta: dict[str, Any] | None = None):
        self.root_dir = os.path.abspath(root_dir)
        self.meta = meta or {}
        self.episode: dict[str, Any] | None = None
        self.episode_dir: str | None = None
        os.makedirs(os.path.join(self.root_dir, "episodes"), exist_ok=True)

    @property
    def active(self) -> bool:
        return self.episode is not None and self.episode.get("status") == "running"

    def start_episode(self, task: str | None, system_prompt: str | None) -> None:
        if self.active:
            self.end_episode("interrupted")
        episode_id = f"{datetime.now():%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:6]}"
        self.episode_dir = os.path.join(self.root_dir, "episodes", episode_id)
        os.makedirs(os.path.join(self.episode_dir, "images"), exist_ok=True)
        self.episode = {
            "episode_id": episode_id,
            "task": task,
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "ended_at": None,
            "status": "running",
            "final_message": None,
            "label": None,
            "note": "",
            "meta": self.meta,
            "system_prompt": system_prompt,
            "steps": [],
        }
        self._save()

    def record_step(
        self,
        *,
        user_text: str,
        screenshot_base64: str | None,
        width: int,
        height: int,
        current_app: str | None,
        thinking: str,
        action: str,
        raw_response: str | None,
        parsed_action: dict[str, Any] | None,
        success: bool,
        message: str | None,
        finished: bool,
    ) -> None:
        if not self.active:
            return
        index = len(self.episode["steps"])
        image = None
        if screenshot_base64:
            image = f"images/step_{index:03d}.png"
            with open(os.path.join(self.episode_dir, image), "wb") as f:
                f.write(base64.b64decode(screenshot_base64))
        self.episode["steps"].append(
            {
                "index": index,
                "time": time.time(),
                "current_app": current_app,
                "image": image,
                "width": width,
                "height": height,
                "user_text": user_text,
                "thinking": thinking,
                "action": action,
                "raw_response": raw_response,
                "parsed_action": parsed_action,
                "result": {"success": success, "message": message},
                "finished": finished,
            }
        )
        self._save()

    def end_episode(self, status: str, final_message: str | None = None) -> None:
        if not self.active:
            return
        self.episode["status"] = status
        self.episode["final_message"] = final_message
        self.episode["ended_at"] = datetime.now().isoformat(timespec="seconds")
        self._save()

    def set_label(self, label: str | None, note: str = "") -> None:
        """Label the most recent episode (after it ended)."""
        if self.episode is None:
            return
        self.episode["label"] = label
        if note:
            self.episode["note"] = note
        self._save()

    def _save(self) -> None:
        path = os.path.join(self.episode_dir, "episode.json")
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.episode, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, path)
