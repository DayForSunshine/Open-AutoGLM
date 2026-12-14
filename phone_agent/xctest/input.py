"""Input utilities for iOS device text input via WebDriverAgent."""

import time

from phone_agent.errors import DeviceCommandError
from phone_agent.xctest.device import _wda_post, check_wda_response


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


def type_text(
    text: str,
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    frequency: int = 60,
) -> None:
    """
    Type text into the currently focused input field.

    Args:
        text: The text to type.
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        frequency: Typing frequency (keys per minute). Default is 60.

    Raises:
        DeviceCommandError: If WDA is unreachable or rejects the input.

    Note:
        The input field must be focused before calling this function.
        Use tap() to focus on the input field first.
    """
    url = _get_wda_session_url(wda_url, session_id, "wda/keys")
    _wda_post(url, timeout=30, json={"value": list(text), "frequency": frequency})


def clear_text(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
) -> None:
    """
    Clear text in the currently focused input field.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.

    Raises:
        DeviceCommandError: If neither the element clear nor the backspace
            fallback could be sent.

    Note:
        This sends a clear command to the active element, falling back to
        backspaces when there is no active element or the clear is rejected.
        The input field must be focused before calling this function.
    """
    import requests

    try:
        url = _get_wda_session_url(wda_url, session_id, "element/active")
        response = requests.get(url, timeout=10, verify=False)
        check_wda_response(url, response)
        value = response.json().get("value") or {}
        element_id = value.get("ELEMENT") or value.get("element-6066-11e4-a52e-4f735466cecf")
        if element_id:
            clear_url = _get_wda_session_url(wda_url, session_id, f"element/{element_id}/clear")
            _wda_post(clear_url, timeout=10)
            return
    except (requests.RequestException, DeviceCommandError, ValueError, AttributeError) as e:
        print(f"Element clear unavailable ({e}), falling back to backspaces")

    # Fallback: send backspace commands (raises if this fails too)
    _clear_with_backspace(wda_url, session_id)


def _clear_with_backspace(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    max_backspaces: int = 100,
) -> None:
    """
    Clear text by sending backspace keys.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        max_backspaces: Maximum number of backspaces to send.

    Raises:
        DeviceCommandError: If WDA is unreachable or rejects the keys.
    """
    url = _get_wda_session_url(wda_url, session_id, "wda/keys")

    # Send backspace character multiple times
    backspace_char = "\u0008"  # Backspace Unicode character
    _wda_post(url, timeout=10, json={"value": [backspace_char] * max_backspaces})


def send_keys(
    keys: list[str],
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
) -> None:
    """
    Send a sequence of keys.

    Args:
        keys: List of keys to send.
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.

    Raises:
        DeviceCommandError: If WDA is unreachable or rejects the keys.

    Example:
        >>> send_keys(["H", "e", "l", "l", "o"])
        >>> send_keys(["\n"])  # Send enter key
    """
    url = _get_wda_session_url(wda_url, session_id, "wda/keys")
    _wda_post(url, timeout=10, json={"value": keys})


def press_enter(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
    delay: float = 0.5,
) -> None:
    """
    Press the Enter/Return key.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
        delay: Delay in seconds after pressing enter.
    """
    send_keys(["\n"], wda_url, session_id)
    time.sleep(delay)


def hide_keyboard(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
) -> None:
    """
    Hide the on-screen keyboard.

    Deliberately best-effort (failures are only printed): WDA rejects
    keyboard/dismiss when no keyboard is shown and on many iPhones, and the
    text has already been typed by then, so this must not fail the action.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.
    """
    try:
        import requests

        url = f"{wda_url.rstrip('/')}/wda/keyboard/dismiss"

        requests.post(url, timeout=10, verify=False)

    except ImportError:
        print("Error: requests library required. Install: pip install requests")
    except Exception as e:
        print(f"Error hiding keyboard: {e}")


def is_keyboard_shown(
    wda_url: str = "http://localhost:8100",
    session_id: str | None = None,
) -> bool:
    """
    Check if the on-screen keyboard is currently shown.

    Args:
        wda_url: WebDriverAgent URL.
        session_id: Optional WDA session ID.

    Returns:
        True if keyboard is shown, False otherwise.
    """
    try:
        import requests

        url = _get_wda_session_url(wda_url, session_id, "wda/keyboard/shown")

        response = requests.get(url, timeout=5, verify=False)

        if response.status_code == 200:
            data = response.json()
            return data.get("value", False)

    except ImportError:
        print("Error: requests library required. Install: pip install requests")
    except Exception:
        pass

    return False


def set_pasteboard(
    text: str,
    wda_url: str = "http://localhost:8100",
) -> None:
    """
    Set the device pasteboard (clipboard) content.

    Args:
        text: Text to set in pasteboard.
        wda_url: WebDriverAgent URL.

    Note:
        This can be useful for inputting large amounts of text.
        After setting pasteboard, you can simulate paste gesture.
    """
    try:
        import requests

        url = f"{wda_url.rstrip('/')}/wda/setPasteboard"

        requests.post(
            url, json={"content": text, "contentType": "plaintext"}, timeout=10, verify=False
        )

    except ImportError:
        print("Error: requests library required. Install: pip install requests")
    except Exception as e:
        print(f"Error setting pasteboard: {e}")


def get_pasteboard(
    wda_url: str = "http://localhost:8100",
) -> str | None:
    """
    Get the device pasteboard (clipboard) content.

    Args:
        wda_url: WebDriverAgent URL.

    Returns:
        Pasteboard content or None if failed.
    """
    try:
        import requests

        url = f"{wda_url.rstrip('/')}/wda/getPasteboard"

        response = requests.post(url, timeout=10, verify=False)

        if response.status_code == 200:
            data = response.json()
            return data.get("value")

    except ImportError:
        print("Error: requests library required. Install: pip install requests")
    except Exception as e:
        print(f"Error getting pasteboard: {e}")

    return None
