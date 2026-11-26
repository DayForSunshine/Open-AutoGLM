"""Screenshot utilities for capturing Android device screen."""

import base64
import os
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from io import BytesIO
from typing import Tuple

from PIL import Image


@dataclass
class Screenshot:
    """Represents a captured screenshot."""

    base64_data: str
    width: int
    height: int
    is_sensitive: bool = False
    error: str | None = None


MAX_CONSECUTIVE_FAILURES = 3
_consecutive_failures = 0

# screencap 在安全页面（FLAG_SECURE，如支付密码页）被系统拒绝时的输出特征。
# 只匹配这些明确的特征串，避免把 adb 连接错误等真实故障误判成敏感页面。
SENSITIVE_SCREEN_MARKERS = (
    "Status: -1",
    "Screen capture failed",
    "Capturing failed",
)


def get_screenshot(device_id: str | None = None, timeout: int = 10) -> Screenshot:
    """
    Capture a screenshot from the connected Android device.

    Args:
        device_id: Optional ADB device ID for multi-device setups.
        timeout: Timeout in seconds for screenshot operations.

    Returns:
        Screenshot object containing base64 data and dimensions.

    Note:
        If the screenshot fails (e.g., on sensitive screens like payment pages),
        no image is returned (base64_data is empty) and is_sensitive=True is set,
        so the caller can tell the model directly instead of showing it a
        meaningless black image.
        If a real error occurs (timeout, device offline, ...), the returned
        Screenshot likewise has no image and carries the failure reason in
        `error`. If that happens MAX_CONSECUTIVE_FAILURES times in a row, a
        RuntimeError is raised instead of returning another fallback, so the
        task stops instead of running blind indefinitely.
    """
    global _consecutive_failures

    temp_path = os.path.join(tempfile.gettempdir(), f"screenshot_{uuid.uuid4()}.png")  #生成一个唯一的临时文件路径，用来保存截图
    adb_prefix = _get_adb_prefix(device_id)

    try:
        # 先删掉设备上残留的旧截图，防止 screencap 失败后 pull 到上一次的图被当成成功
        subprocess.run(
            adb_prefix + ["shell", "rm", "-f", "/sdcard/tmp.png"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        # Execute screenshot command
        result = subprocess.run(  #对比后面95行的subprocess.run，这里接收返回的CompletedProcess 对象，包含 args（执行的命令）、returncode（退出码）、stdout、stderr。后面读取它的stdout, stderr判断是不是"敏感页面导致截图被拒绝"
            adb_prefix + ["shell", "screencap", "-p", "/sdcard/tmp.png"],
            capture_output=True,  #捕获 stdout/stderr
            text=True,            #让输出是字符串而非字节
            timeout=timeout,      #timeout 超时会抛出 subprocess.TimeoutExpired，被下面的 except 捕获。
        )

        # Check for screenshot failure (sensitive screen) - expected behavior, not an error
        output = result.stdout + result.stderr
        if any(marker in output for marker in SENSITIVE_SCREEN_MARKERS):  #检查命令输出，如果包含安全页面的特征串，说明当前是"敏感页面"（如支付页面）导致系统拒绝截图——这是安卓的预期行为而非异常。此时把失败计数清零（因为这不算真正的错误），并返回一个空图占位的 Screenshot，标记 is_sensitive=True，让上层能直接告诉模型"这是敏感页面看不到"。
            _consecutive_failures = 0
            return _create_fallback_screenshot(is_sensitive=True)  #标记敏感页面

        # 非敏感页面但 screencap 返回非 0，属于真实故障，计入连续失败次数
        if result.returncode != 0:
            raise RuntimeError(
                f"screencap failed (exit {result.returncode}): {output.strip()}"
            )

        # Pull screenshot to local temp path
        subprocess.run(             #直接检查本地文件是否真的存在判断是否图像拉取成功，所以这里不需要用到 CompletedProcess，返回值就没被变量接收
            adb_prefix + ["pull", "/sdcard/tmp.png", temp_path],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if not os.path.exists(temp_path):
            raise RuntimeError("adb pull did not produce a local screenshot file")

        # Read and encode image
        img = Image.open(temp_path)
        width, height = img.size

        buffered = BytesIO()
        img.save(buffered, format="PNG")
        base64_data = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # Cleanup
        os.remove(temp_path)        #如果在 os.remove 之前抛了异常，比如Image.open 出错，临时文件就会留在磁盘上。建议用 try/finally 保证文件一定被删除。

        _consecutive_failures = 0
        return Screenshot(
            base64_data=base64_data, width=width, height=height, is_sensitive=False
        )

    except Exception as e:  #print(f"Screenshot error: {e}")
        _consecutive_failures += 1
        print(
            f"⚠️  Screenshot error ({_consecutive_failures}/{MAX_CONSECUTIVE_FAILURES} "
            f"consecutive failures): {e}"
        )

        if _consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(
                f"Screenshot failed {_consecutive_failures} times in a row "
                f"(latest error: {e}). Check the device connection (adb devices) "
                "and restart the task."
            ) from e                    #from e 让 RuntimeError 保留原始异常的上下文，便于调试。

        return _create_fallback_screenshot(is_sensitive=False, error=str(e))

def _get_adb_prefix(device_id: str | None) -> list:
    """Get ADB command prefix with optional device specifier."""
    if device_id:
        return ["adb", "-s", device_id]
    return ["adb"]

def _create_fallback_screenshot(
    is_sensitive: bool, error: str | None = None
) -> Screenshot:
    """Create a fallback Screenshot with no image when capture fails.

    Deliberately carries no image data (base64_data is empty) instead of a
    black placeholder image, so the caller can surface the failure reason to
    the model as text rather than showing it a fake, information-free screen.
    """
    default_width, default_height = 1080, 2400

    return Screenshot(
        base64_data="",             #从返回全黑图进一步修改为去掉图片输入
        width=default_width,
        height=default_height,
        is_sensitive=is_sensitive,
        error=error,
    )

'''
def _create_fallback_screenshot(is_sensitive: bool) -> Screenshot:
    """Create a black fallback image when screenshot fails."""
    default_width, default_height = 1080, 2400

    black_img = Image.new("RGB", (default_width, default_height), color="black")
    buffered = BytesIO()
    black_img.save(buffered, format="PNG")
    base64_data = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return Screenshot(
        base64_data=base64_data,
        width=default_width,
        height=default_height,
        is_sensitive=is_sensitive,
    )
'''
