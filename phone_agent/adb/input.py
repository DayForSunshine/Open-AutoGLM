"""Input utilities for Android device text input."""

import base64

from phone_agent.adb.connection import run_adb_command
from phone_agent.errors import DeviceCommandError

ADB_KEYBOARD_IME = "com.android.adbkeyboard/.AdbIME"


def type_text(text: str, device_id: str | None = None) -> None:
    """
    Type text into the currently focused input field using ADB Keyboard.

    Args:
        text: The text to type.
        device_id: Optional ADB device ID for multi-device setups.

    Raises:
        DeviceCommandError: If the broadcast could not be sent.

    Note:
        Requires ADB Keyboard to be installed on the device.
        See: https://github.com/nicnocquee/AdbKeyboard
        `am broadcast` succeeds even when nobody receives it, so this cannot
        tell whether ADB Keyboard consumed the text; that is why
        detect_and_set_adb_keyboard() verifies ADB Keyboard is the active IME.
        Empty text is a no-op: `adb shell` drops the empty argument, leaving
        `--es msg` without a value, which `am broadcast` rejects.
    """
    if not text:
        return

    adb_prefix = _get_adb_prefix(device_id)
    encoded_text = base64.b64encode(text.encode("utf-8")).decode("utf-8")

    run_adb_command(
        adb_prefix
        + [
            "shell",
            "am",
            "broadcast",
            "-a",
            "ADB_INPUT_B64",
            "--es",
            "msg",
            encoded_text,
        ]
    )


def clear_text(device_id: str | None = None) -> None:
    """
    Clear text in the currently focused input field.

    Args:
        device_id: Optional ADB device ID for multi-device setups.

    Raises:
        DeviceCommandError: If the broadcast could not be sent.
    """
    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(adb_prefix + ["shell", "am", "broadcast", "-a", "ADB_CLEAR_TEXT"])


def detect_and_set_adb_keyboard(device_id: str | None = None) -> str:
    """
    Detect current keyboard and switch to ADB Keyboard if needed.

    Args:
        device_id: Optional ADB device ID for multi-device setups.

    Returns:
        The original keyboard IME identifier for later restoration.

    Raises:
        DeviceCommandError: If the current IME cannot be read, or ADB
            Keyboard is still not the active IME after switching (usually it
            is not installed / not enabled). Typing would otherwise "succeed"
            while no text ever reaches the input field.
    """
    adb_prefix = _get_adb_prefix(device_id)

    current_ime = _get_current_ime(adb_prefix)

    if current_ime != ADB_KEYBOARD_IME:
        run_adb_command(adb_prefix + ["shell", "ime", "set", ADB_KEYBOARD_IME])
        # `ime set` prints an error but can still exit 0 when the IME is not
        # installed, so confirm the switch by reading the setting back.
        active_ime = _get_current_ime(adb_prefix)
        if active_ime != ADB_KEYBOARD_IME:
            raise DeviceCommandError(
                f"Could not switch to ADB Keyboard (active IME is {active_ime!r}). "
                "Install and enable ADB Keyboard on the device: "
                "https://github.com/senzhk/ADBKeyBoard",
                message_key="err_adb_keyboard_missing",
                active_ime=active_ime or "null",
            )

    return current_ime


def restore_keyboard(ime: str, device_id: str | None = None) -> None:
    """
    Restore the original keyboard IME.

    Args:
        ime: The IME identifier to restore.
        device_id: Optional ADB device ID for multi-device setups.

    Raises:
        DeviceCommandError: If the restore command fails.
    """
    # "null": the device had no default IME set; nothing to restore.
    if not ime or ime == "null" or ime == ADB_KEYBOARD_IME:
        return

    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(adb_prefix + ["shell", "ime", "set", ime])


def _get_current_ime(adb_prefix: list) -> str:
    # stdout only: the old code returned stdout + stderr, so an adb error
    # message could be "restored" as if it were an IME id.
    result = run_adb_command(
        adb_prefix + ["shell", "settings", "get", "secure", "default_input_method"]
    )
    return result.stdout.strip()


def _get_adb_prefix(device_id: str | None) -> list:
    """Get ADB command prefix with optional device specifier."""
    if device_id:
        return ["adb", "-s", device_id]
    return ["adb"]
