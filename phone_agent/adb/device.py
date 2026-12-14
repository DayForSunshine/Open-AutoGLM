"""Device control utilities for Android automation."""

import os
import re
import subprocess
import time
from typing import List, Optional, Tuple

from phone_agent.adb.connection import adb_failure, run_adb_command
from phone_agent.config.apps import APP_PACKAGES
from phone_agent.config.timing import TIMING_CONFIG
from phone_agent.errors import DeviceCommandError


def get_current_app(device_id: str | None = None) -> str:
    """
    Get the currently focused app name.

    Args:
        device_id: Optional ADB device ID for multi-device setups.

    Returns:
        The app name from APP_PACKAGES if the foreground package is
        registered, "System Home" if the launcher is focused, otherwise the
        foreground app's raw package name (e.g. "com.xxx.yyy").

    Raises:
        ValueError: If the current foreground app cannot be determined
            (dumpsys failed, or no package can be parsed from the focused
            window). This return value feeds directly into the screen_info
            shown to the model, so a wrong guess (e.g. silently reporting
            "System Home" when that's not actually true) is worse than
            failing loudly — the model would act on a false premise about
            the screen state. An unregistered package name is still the
            truth, so it is returned rather than raised.
        subprocess.TimeoutExpired: If `adb shell dumpsys window` does not
            finish within 10 seconds (device hung / adb unresponsive).
    """
    adb_prefix = _get_adb_prefix(device_id)

    # timeout: 设备卡住/adb 无响应时抛 subprocess.TimeoutExpired，而不是无限阻塞；
    # 该异常会被 agent.py 的 _execute_step 捕获并结束任务。
    result = subprocess.run(
        adb_prefix + ["shell", "dumpsys", "window"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=10,
    )
    output = result.stdout
    if not output or result.returncode != 0:    #相比原来只有if not output，这里多了一个判断 result.returncode != 0，表示如果 adb shell dumpsys window 命令执行失败（返回码非 0），也会抛出 ValueError，而不是继续往下解析输出。
        raise ValueError(
            f"dumpsys window failed (returncode={result.returncode}, "
            f"stdout={output.strip()!r}, stderr={result.stderr.strip()!r})"
        )

    # Parse window focus info
    focus_lines = [     #从 adb shell dumpsys window 的输出中提取出包含 mCurrentFocus 或 mFocusedApp 的行，这些行包含了当前前台应用的包名和活动信息。后面都是基于这些行来匹配 APP_PACKAGES 中的已知包名或者launcher，判断当前前台应用。
        line
        for line in output.split("\n")
        if "mCurrentFocus" in line or "mFocusedApp" in line     
    ]
    if not focus_lines:
        raise ValueError(
            "No mCurrentFocus/mFocusedApp line found in dumpsys window output; "
            "cannot determine the current foreground app"
        )

    for line in focus_lines:
        for app_name, package in APP_PACKAGES.items():
            if package in line:
                return app_name

    # No known app package matched. This is normal when the launcher is
    # focused (device is on the home screen) - the launcher's package
    # varies by OEM (com.android.launcher3, com.miui.home, ...) but its
    # focused window/activity name reliably contains "launcher".
    if any("launcher" in line.lower() for line in focus_lines):
        return "System Home"

    # Foreground app is real but not registered in APP_PACKAGES: report its
    # actual package name (e.g. "com.xxx.yyy") and let the model decide what
    # to do from it plus the screenshot, instead of ending the whole task.
    for line in focus_lines:
        match = _FOCUS_PACKAGE_RE.search(line)
        if match:
            return match.group(1)    #Since the regex captures the package name in group 1, this returns the raw package name of the foreground app (e.g., "com.example.app") if it is not registered in APP_PACKAGES.          

    raise ValueError(
        "Cannot parse the foreground app package from dumpsys window: "
        f"{focus_lines[-1].strip()!r}"  #why [-1]? Because the last line is usually the most relevant one, containing the actual focused window info.
    )


# Package in a focus line, e.g. "mCurrentFocus=Window{1a2b u0 com.xxx.yyy/com.xxx.yyy.MainActivity}"
# or "mFocusedApp=ActivityRecord{3c4d u0 com.xxx.yyy/.MainActivity t12}".
_FOCUS_PACKAGE_RE = re.compile(r"\s([A-Za-z][\w]*(?:\.[\w]+)+)/")


def tap(
    x: int, y: int, device_id: str | None = None, delay: float | None = None
) -> None:
    """
    Tap at the specified coordinates.

    Args:
        x: X coordinate.
        y: Y coordinate.
        device_id: Optional ADB device ID.
        delay: Delay in seconds after tap. If None, uses configured default.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_tap_delay

    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(adb_prefix + ["shell", "input", "tap", str(x), str(y)])
    time.sleep(delay)


def double_tap(
    x: int, y: int, device_id: str | None = None, delay: float | None = None
) -> None:
    """
    Double tap at the specified coordinates.

    Args:
        x: X coordinate.
        y: Y coordinate.
        device_id: Optional ADB device ID.
        delay: Delay in seconds after double tap. If None, uses configured default.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_double_tap_delay

    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(adb_prefix + ["shell", "input", "tap", str(x), str(y)])
    time.sleep(TIMING_CONFIG.device.double_tap_interval)
    run_adb_command(adb_prefix + ["shell", "input", "tap", str(x), str(y)])
    time.sleep(delay)


def long_press(
    x: int,
    y: int,
    duration_ms: int = 3000,
    device_id: str | None = None,
    delay: float | None = None,
) -> None:
    """
    Long press at the specified coordinates.

    Args:
        x: X coordinate.
        y: Y coordinate.
        duration_ms: Duration of press in milliseconds.
        device_id: Optional ADB device ID.
        delay: Delay in seconds after long press. If None, uses configured default.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_long_press_delay

    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(
        adb_prefix
        + ["shell", "input", "swipe", str(x), str(y), str(x), str(y), str(duration_ms)],
        timeout=duration_ms / 1000 + 10,  # the command itself blocks for duration_ms
    )
    time.sleep(delay)


def swipe(
    start_x: int,
    start_y: int,
    end_x: int,
    end_y: int,
    duration_ms: int | None = None,
    device_id: str | None = None,
    delay: float | None = None,
) -> None:
    """
    Swipe from start to end coordinates.

    Args:
        start_x: Starting X coordinate.
        start_y: Starting Y coordinate.
        end_x: Ending X coordinate.
        end_y: Ending Y coordinate.
        duration_ms: Duration of swipe in milliseconds (auto-calculated if None).
        device_id: Optional ADB device ID.
        delay: Delay in seconds after swipe. If None, uses configured default.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_swipe_delay

    adb_prefix = _get_adb_prefix(device_id)

    if duration_ms is None:
        # Calculate duration based on distance
        dist_sq = (start_x - end_x) ** 2 + (start_y - end_y) ** 2
        duration_ms = int(dist_sq / 1000)
        duration_ms = max(1000, min(duration_ms, 2000))  # Clamp between 1000-2000ms

    run_adb_command(
        adb_prefix
        + [
            "shell",
            "input",
            "swipe",
            str(start_x),
            str(start_y),
            str(end_x),
            str(end_y),
            str(duration_ms),
        ],
        timeout=duration_ms / 1000 + 10,
    )
    time.sleep(delay)


def back(device_id: str | None = None, delay: float | None = None) -> None:
    """
    Press the back button.

    Args:
        device_id: Optional ADB device ID.
        delay: Delay in seconds after pressing back. If None, uses configured default.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_back_delay

    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(adb_prefix + ["shell", "input", "keyevent", "4"])
    time.sleep(delay)


def home(device_id: str | None = None, delay: float | None = None) -> None:
    """
    Press the home button.

    Args:
        device_id: Optional ADB device ID.
        delay: Delay in seconds after pressing home. If None, uses configured default.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_home_delay

    adb_prefix = _get_adb_prefix(device_id)

    run_adb_command(adb_prefix + ["shell", "input", "keyevent", "KEYCODE_HOME"])
    time.sleep(delay)


def launch_app(
    app_name: str, device_id: str | None = None, delay: float | None = None
) -> bool:
    """
    Launch an app by name.

    Args:
        app_name: The app name (must be in APP_PACKAGES).
        device_id: Optional ADB device ID.
        delay: Delay in seconds after launching. If None, uses configured default.

    Returns:
        True if the launch command succeeded, False if the app is unknown
        (not in APP_PACKAGES) or its package is not installed on the device.

    Raises:
        DeviceCommandError: If adb/monkey itself failed (device offline,
            timeout, ...). That is a device problem, not "app not found", so
            it is raised rather than folded into the False return value.

    Note:
        True means monkey dispatched the launcher intent; it does not prove
        the app actually reached the foreground. The next step's
        screenshot / get_current_app() is what confirms that.
    """
    if delay is None:
        delay = TIMING_CONFIG.device.default_launch_delay

    if app_name not in APP_PACKAGES:
        return False

    adb_prefix = _get_adb_prefix(device_id)
    package = APP_PACKAGES[app_name]

    # adb [-s <device_id>] shell monkey -p com.tencent.mm -c android.intent.category.LAUNCHER 1
    # check=False: inspect the output before the return code, so that
    # "package not installed" (monkey aborts, non-zero exit) is reported as
    # app-not-found instead of a generic adb failure.
    result = run_adb_command(
        adb_prefix
        + [
            "shell",
            "monkey",
            "-p",
            package,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        ],
        timeout=20,
        check=False,
    )
    output = f"{result.stdout}\n{result.stderr}"
    if "No activities found" in output:
        return False
    if result.returncode != 0 or "monkey aborted" in output:
        raise adb_failure(
            adb_prefix,
            result,
            message=(
                f"Failed to launch {app_name} ({package}), returncode={result.returncode}: "
                f"{output.strip() or 'no output'}"
            ),
        )

    time.sleep(delay)
    return True


def _get_adb_prefix(device_id: str | None) -> list:
    """Get ADB command prefix with optional device specifier."""
    if device_id:
        return ["adb", "-s", device_id]
    return ["adb"]
