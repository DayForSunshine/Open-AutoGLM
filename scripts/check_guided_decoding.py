#!/usr/bin/env python3
"""
Check whether the vLLM server enforces ACTION_GRAMMAR (phone_agent/model/grammar.py).

Sends one text-only prompt that invites a free-form answer, once per mode:
    off                 no constraint (baseline: the model answers freely)
    structured_outputs  extra_body={"structured_outputs": {"grammar": ...}}  (newer vLLM)
    legacy              extra_body={"guided_grammar": ...}                   (older vLLM)
and reports whether each output matches the <think>...</think>\\n<answer>...</answer>
format. On a working setup, the mode matching your vLLM version says MATCH and
"off" usually does not; a mode the server doesn't understand is silently ignored
and looks like "off".

Usage:
    python scripts/check_guided_decoding.py [--base-url http://HOST:8003/v1] [--model autoglm-phone-9b]
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI  # noqa: E402

from phone_agent.model.client import ModelClient, ModelConfig  # noqa: E402

# Same shape as ACTION_GRAMMAR's root rule; the action itself is checked loosely.
# Requests use skip_special_tokens=False so the <think>/<answer> special tokens
# stay visible in the output.
FORMAT_RE = re.compile(
    r"(<think>)?[^<]*</think>\n?<answer>(do|finish)\(.*\)(</answer>)?", re.S
)
# Ends the action with a ')' and allows no extra text after it: free text after
# the action (common without the grammar) makes the output NO MATCH.
ACTION_END_RE = re.compile(r"\)(</answer>)?(<\|[a-z]+\|>)?$")

PROMPT = "用一句话介绍一下你自己，然后再补充两句你的使用建议。"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--base-url", default=os.getenv("PHONE_AGENT_BASE_URL", "http://10.221.6.86:8003/v1")
    )
    parser.add_argument("--model", default=os.getenv("PHONE_AGENT_MODEL", "autoglm-phone-9b"))
    parser.add_argument("--max-tokens", type=int, default=1500)
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    modes = {
        "off": ModelConfig(use_guided_decoding=False),
        "structured_outputs": ModelConfig(guided_decoding_api="structured_outputs"),
        "legacy": ModelConfig(guided_decoding_api="legacy"),
    }

    for name, config in modes.items():
        extra_body = {**ModelClient(config)._build_extra_body(), "skip_special_tokens": False}
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": PROMPT}],
                max_tokens=args.max_tokens,
                temperature=0.0,
                extra_body=extra_body,
            )
        except Exception as e:
            print(f"=== {name}: REQUEST FAILED: {e}\n")
            continue
        content = (resp.choices[0].message.content or "").strip()
        ok = FORMAT_RE.fullmatch(content) and ACTION_END_RE.search(content)
        print(
            f"=== {name}: {'MATCH' if ok else 'NO MATCH'} "
            f"(finish_reason={resp.choices[0].finish_reason}, "
            f"{resp.usage.completion_tokens} tokens)"
        )
        print("  head:", repr(content[:120]))
        print("  tail:", repr(content[-200:]))
        print()


if __name__ == "__main__":
    main()
