"""Exceptions shared by the device backends (adb / hdc / xctest)."""

from typing import Any


class DeviceCommandError(RuntimeError):
    """A device command was sent, but the device side reported that it failed.

    Raised instead of returning normally so that ActionHandler.execute() turns
    it into ActionResult(success=False, ...) rather than reporting a tap/swipe/
    type that never happened as a success.

    Most failures are unforeseeable (raw adb/hdc/WDA output), so the message is
    just that output. For failures we can anticipate and explain (e.g. ADB
    Keyboard not installed), pass `message_key` (an i18n key in
    phone_agent/config/i18n.py) plus its format params: render(lang) then gives
    the model a localized, actionable explanation instead.
    """

    def __init__(self, message: str, message_key: str | None = None, **params: Any):
        super().__init__(message)
        self.message_key = message_key
        self.params = params

    def render(self, lang: str) -> str:
        """Message for the model in `lang`; raw message if there is no i18n key."""
        if self.message_key is None:
            return str(self)
        from phone_agent.config.i18n import get_message

        return get_message(self.message_key, lang).format(**self.params)
