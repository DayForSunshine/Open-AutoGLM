"""Device control utilities for iOS automation via WebDriverAgent."""

import subprocess
import time
from urllib.parse import urlsplit
from typing import Optional

from phone_agent.config.apps_ios import APP_PACKAGES_IOS as APP_PACKAGES
from phone_agent.errors import DeviceCommandError

SCALE_FACTOR = 3 # 3 for most modern iPhone 

def _get_wda_session_url(wda_url: str, session_id: str | None, endpoint: str) -> str:
    """
    Get the correct WDA URL for a session endpoint.

    Args:
        wda_url: Base WDA URL.
        session_id: Optional session ID.
        endpoint: The endpoint path.

    Returns:
        Full URL for the endpoint.
    """
    base = wda_url.rstrip("/")
    if session_id:
        return f"{base}/session/{session_id}/{endpoint}"
    else:
        # Try to use WDA endpoints without session when possible
        return f"{base}/{endpoint}"


def _wda_post(url: str, timeout: float, json: dict | None = None):
    """
    POST to WebDriverAgent and raise if the command did not succeed.

    The action functions used to fire requests.post() without looking at the
    response and wrapped everything in `except Exception: print(...)`, so a
    tap on a dead/unreachable WDA was still reported to the model as success.

    Raises:
        DeviceCommandError: On connection error/timeout, a non-2xx status, or
            a WDA error payload ({"value": {"error": ...}} or a non-zero
            legacy "status").
    """
    import requests

    try:
        response = requests.post(url, json=json, timeout=timeout, verify=False)
    except requests.Timeout as e:  # check before ConnectionError: ConnectTimeout is both
        raise DeviceCommandError(
            f"WDA request {url} timed out after {timeout}s: {e}",
            message_key="err_cmd_timeout",
            tool="WebDriverAgent",
            timeout=f"{timeout:g}",
        ) from e
    except requests.ConnectionError as e:
        raise DeviceCommandError(
            f"WDA request {url} failed: {e}",
            message_key="err_wda_unreachable",
            url=f"{urlsplit(url).scheme}://{urlsplit(url).netloc}",
            detail=e,
        ) from e
    except requests.RequestException as e:
        raise DeviceCommandError(f"WDA request {url} failed: {e}") from e
    check_wda_response(url, response)
    return response


def check_wda_response(url: str, response) -> None:
    """Raise DeviceCommandError if a WDA response reports failure."""
    try:
        data = response.json()
    except ValueError:
        data = None

    error = None
    if isinstance(data, dict):
        value = data.get("value")
        if isinstance(value, dict) and value.get("error"):
            error = f"{value.get('error')}: {value.get('message', '')}"
        elif data.get("status") not in (None, 0):
            error = f"status={data.get('status')}: {value}"

    if not 200 <= response.status_code < 300 or error:
        raise DeviceCommandError(
            f"WDA {url} returned HTTP {response.status_code}: "
            f"{error or response.text[:200]}"
        )


def get_current_app(
    wda_url: str = "http://localhost:8100", session_id: str | None = None
) -> str:
    """
    Get the currently active app bundle ID and name.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.

    Returns:
        The app name if recognized, otherwise "System Home".
    """
    try:
        import requests

        # Get active app info from WDA using activeAppInfo endpoint
        response = requests.get(
            f"{wda_url.rstrip('/')}/wda/activeAppInfo", timeout=5, verify=False
        )

        if response.status_code == 200:
            data = response.json()
            # Extract bundle ID from response
            # Response format: {"value": {"bundleId": "com.apple.AppStore", "name": "", "pid": 825, "processArguments": {...}}, "sessionId": "..."}
            value = data.get("value", {})
            bundle_id = value.get("bundleId", "")

            if bundle_id:
                # Try to find app name from bundle ID
                for app_name, package in APP_PACKAGES.items():
                    if package == bundle_id:
                        return app_name

            return "System Home"

    except ImportError:
        print("Error: requests library required. Install: pip install requests")
    except Exception as e:
        print(f"Error getting current app: {e}")

    return "System Home"


def tap(
    x: int,
    y: int,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Tap at the specified coordinates using WebDriver W3C Actions API.

    Args:
        x: X coordinate.
        y: Y coordinate.
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after tap.
    """
    url = _get_wda_session_url(wda_url, session_id, "actions")

    # W3C WebDriver Actions API for tap/click
    actions = {
        "actions": [
            {
                "type": "pointer",
                "id": "finger1",
                "parameters": {"pointerType": "touch"},
                "actions": [
                    {"type": "pointerMove", "duration": 0, "x": x / SCALE_FACTOR, "y": y / SCALE_FACTOR},
                    {"type": "pointerDown", "button": 0},
                    {"type": "pause", "duration": 0.1},
                    {"type": "pointerUp", "button": 0},
                ],
            }
        ]
    }

    _wda_post(url, timeout=15, json=actions)

    time.sleep(delay)



def double_tap(
    x: int,
    y: int,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Double tap at the specified coordinates using WebDriver W3C Actions API.

    Args:
        x: X coordinate.
        y: Y coordinate.
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after double tap.
    """
    url = _get_wda_session_url(wda_url, session_id, "actions")

    # W3C WebDriver Actions API for double tap
    actions = {
        "actions": [
            {
                "type": "pointer",
                "id": "finger1",
                "parameters": {"pointerType": "touch"},
                "actions": [
                    {"type": "pointerMove", "duration": 0, "x": x / SCALE_FACTOR, "y": y / SCALE_FACTOR},
                    {"type": "pointerDown", "button": 0},
                    {"type": "pause", "duration": 100},
                    {"type": "pointerUp", "button": 0},
                    {"type": "pause", "duration": 100},
                    {"type": "pointerDown", "button": 0},
                    {"type": "pause", "duration": 100},
                    {"type": "pointerUp", "button": 0},
                ],
            }
        ]
    }

    _wda_post(url, timeout=10, json=actions)

    time.sleep(delay)



def long_press(
    x: int,
    y: int,
    duration: float = 3.0,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Long press at the specified coordinates using WebDriver W3C Actions API.

    Args:
        x: X coordinate.
        y: Y coordinate.
        duration: Duration of press in seconds.
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after long press.
    """
    url = _get_wda_session_url(wda_url, session_id, "actions")

    # W3C WebDriver Actions API for long press
    # Convert duration to milliseconds
    duration_ms = int(duration * 1000)

    actions = {
        "actions": [
            {
                "type": "pointer",
                "id": "finger1",
                "parameters": {"pointerType": "touch"},
                "actions": [
                    {"type": "pointerMove", "duration": 0, "x": x / SCALE_FACTOR, "y": y / SCALE_FACTOR},
                    {"type": "pointerDown", "button": 0},
                    {"type": "pause", "duration": duration_ms},
                    {"type": "pointerUp", "button": 0},
                ],
            }
        ]
    }

    _wda_post(url, timeout=duration + 10, json=actions)

    time.sleep(delay)



def swipe(
    start_x: int,
    start_y: int,
    end_x: int,
    end_y: int,
    duration: float | None = None,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Swipe from start to end coordinates using WDA dragfromtoforduration endpoint.

    Args:
        start_x: Starting X coordinate.
        start_y: Starting Y coordinate.
        end_x: Ending X coordinate.
        end_y: Ending Y coordinate.
        duration: Duration of swipe in seconds (auto-calculated if None).
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after swipe.
    """
    if duration is None:
        # Calculate duration based on distance
        dist_sq = (start_x - end_x) ** 2 + (start_y - end_y) ** 2
        duration = dist_sq / 1000000  # Convert to seconds
        duration = max(0.3, min(duration, 2.0))  # Clamp between 0.3-2 seconds

    url = _get_wda_session_url(wda_url, session_id, "wda/dragfromtoforduration")

    # WDA dragfromtoforduration API payload
    payload = {
        "fromX": start_x / SCALE_FACTOR,
        "fromY": start_y / SCALE_FACTOR,
        "toX": end_x / SCALE_FACTOR,
        "toY": end_y / SCALE_FACTOR,
        "duration": duration,
    }

    _wda_post(url, timeout=duration + 10, json=payload)

    time.sleep(delay)



def back(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Navigate back (swipe from left edge).

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after navigation.

    Note:
        iOS doesn't have a universal back button. This simulates a back gesture
        by swiping from the left edge of the screen.
    """
    url = _get_wda_session_url(wda_url, session_id, "wda/dragfromtoforduration")

    # Swipe from left edge to simulate back gesture
    payload = {
        "fromX": 0,
        "fromY": 640,
        "toX": 400,
        "toY": 640,
        "duration": 0.3,
    }

    _wda_post(url, timeout=10, json=payload)

    time.sleep(delay)



def home(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Press the home button.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after pressing home.
    """
    url = f"{wda_url.rstrip('/')}/wda/homescreen"

    _wda_post(url, timeout=10)

    time.sleep(delay)



def launch_app(
    app_name: str,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> bool:
    """
    Launch an app by name.

    Args:
        app_name: The app name (must be in APP_PACKAGES).
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after launching.

    Returns:
        True if app was launched, False if app not found (not in APP_PACKAGES).

    Raises:
        DeviceCommandError: If WDA is unreachable or rejects the launch. This
            used to be folded into False and reported as "App not found".
    """
    if app_name not in APP_PACKAGES:
        return False

    bundle_id = APP_PACKAGES[app_name]
    url = _get_wda_session_url(wda_url, session_id, "wda/apps/launch")

    _wda_post(url, timeout=10, json={"bundleId": bundle_id})

    time.sleep(delay)
    return True



def get_screen_size(
    wda_url: str = "http://localhost:8100", session_id: str | None = None
) -> tuple[int, int]:
    """
    Get the screen dimensions.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.

    Returns:
        Tuple of (width, height). Returns (375, 812) as default if unable to fetch.
    """
    try:
        import requests

        url = _get_wda_session_url(wda_url, session_id, "window/size")

        response = requests.get(url, timeout=5, verify=False)

        if response.status_code == 200:
            data = response.json()
            value = data.get("value", {})
            width = value.get("width", 375)
            height = value.get("height", 812)
            return width, height

    except ImportError:
        print("Error: requests library required. Install: pip install requests")
    except Exception as e:
        print(f"Error getting screen size: {e}")

    # Default iPhone screen size (iPhone X and later)
    return 375, 812


def press_button(
    button_name: str,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 1.0,
) -> None:
    """
    Press a physical button.

    Args:
        button_name: Button name (e.g., "home", "volumeUp", "volumeDown").
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after pressing.
    """
    url = f"{wda_url.rstrip('/')}/wda/pressButton"

    _wda_post(url, timeout=10, json={"name": button_name})

    time.sleep(delay)

