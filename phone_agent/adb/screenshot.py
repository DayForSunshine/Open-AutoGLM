"""Screenshot utilities for capturing Android device screen."""

import base64
import os
import re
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
    # 非空表示当前页面必须交给用户手动处理，值是触发它的页面/窗口/图层名。
    # 支付、密码等敏感页面：is_sensitive=True、没有图；DRM 受保护内容只是看不到，不需要接管，此字段为空。
    # 系统权限弹窗：is_sensitive=False、有正常截图，只是不让模型代为授权或拒绝
    # 锁屏/熄屏：is_sensitive=False、没有图，交给用户点亮并解锁
    takeover_reason: str | None = None
    # 接管的原因类别，对应 i18n 里的 "<kind>_takeover" / "<kind>_taken_over" 提示：
    # "sensitive"、"permission" 或 "locked"
    takeover_kind: str = "sensitive"


MAX_CONSECUTIVE_FAILURES = 3

# 敏感页面的识别以通用检测为主（安全窗口、安全图层、screencap 特征串），这个名单只是补充：
# 专门覆盖"没有禁止截图、但也不该让 agent 操作"的支付页。不需要也不可能列全所有 App，
# 禁止截图的支付页（如支付宝 MspContainerActivity）已被通用检测覆盖，不用加进来。
# 匹配方式：当前焦点 Activity 的组件名（小写后）包含其中任一子串。
# 已在真机上核实：美团 com.sankuai.meituan/com.meituan.android.cashier.activity.MTCashierActivity（未加安全标志）
CASHIER_ACTIVITY_PATTERNS = (
    "cashier",
)
_consecutive_failures = 0

# 系统运行时权限弹窗（定位、相机、通知等"允许/拒绝"对话框）：交给用户决定，不让模型代为授权。
# 匹配方式同上：焦点 Activity/窗口的组件名（小写后）包含其中任一子串。
#   - AOSP / 原生 / Google：com.android.permissioncontroller、com.google.android.permissioncontroller
#   - 各厂商沿用的 .permission.ui.GrantPermissionsActivity（如 MIUI 的 com.lbe.security.miui）
#   - ColorOS / OPPO：com.coloros.securitypermission、com.oplus.securitypermission
#   - vivo：com.vivo.permissionmanager
# 除 AOSP 外未在真机上逐一核实；没识别到时，可以在弹窗出现时运行
#   adb shell dumpsys window | grep -E "mCurrentFocus|mFocusedApp"
# 把组件名里的特征子串加进来。App 自己画的"去开启定位"之类提示框不是系统弹窗，查不到，
# 由系统提示词里的规则让模型执行 Take_over。
PERMISSION_DIALOG_PATTERNS = (
    "permissioncontroller",
    "grantpermissions",
    "securitypermission",
    "permissionmanager",
)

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
        # 一次 dumpsys window 同时拿到锁屏状态、焦点 Activity 和窗口列表（约 0.1 秒）
        window_dump = _dump_window_state(adb_prefix, timeout)

        # 熄屏或锁屏：不截图，直接交给用户点亮并解锁。必须在安全窗口检查之前：
        # 锁屏界面画在 SystemUI 的 StatusBar/NotificationShade 窗口里，部分机型（如荣耀
        # Android 10）锁屏时会给它加 FLAG_SECURE，否则会被误判成支付/密码页
        lock_state = _find_lock_state(window_dump)
        if lock_state:
            print(f"🔒 Device is locked or the screen is off, handing over to the user: {lock_state}")
            _consecutive_failures = 0
            return Screenshot(
                base64_data="", width=1080, height=2400, is_sensitive=False,
                takeover_reason=lock_state, takeover_kind="locked",
            )

        # 先删掉设备上残留的旧截图，防止 screencap 失败后 pull 到上一次的图被当成成功
        subprocess.run(
            adb_prefix + ["shell", "rm", "-f", "/sdcard/tmp.png"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        # Execute screenshot command
        result = subprocess.run(  #对比后面的subprocess.run，这里接收返回的CompletedProcess 对象，包含 args（执行的命令）、returncode（退出码）、stdout、stderr。后面读取它的stdout, stderr判断是不是"敏感页面导致截图被拒绝"
            adb_prefix + ["shell", "screencap", "-p", "/sdcard/tmp.png"],
            capture_output=True,  #捕获 stdout/stderr
            text=True,            #让输出是字符串而非字节
            timeout=timeout,      #timeout 超时会抛出 subprocess.TimeoutExpired，被下面的 except 捕获。
        )

        output = result.stdout + result.stderr

        # 敏感页面（支付、密码等）：不把图发给模型，并标记 takeover_reason，由 agent 在
        # 调用模型之前直接交给用户接管。识别来源（任一命中即可，按开销从小到大）：
        #   - 屏幕上有 FLAG_SECURE 安全窗口（主要依据；screencap 返回 0、返回 1、
        #     截出黑图或真实内容都能识别，如 Android 10 上只返回 1 且无输出）
        #   - screencap 输出特征串（"Status: -1" 等，兼容其他系统版本）
        #   - 焦点页面命中收银台名单（补充没加安全标志的支付页，如美团）
        #   - 安全图层（见下方 returncode 分支和截图后的纯黑区域检查）
        secure_windows = _find_secure_windows(window_dump)
        marker_hit = any(marker in output for marker in SENSITIVE_SCREEN_MARKERS)
        cashier = _find_cashier_activity(window_dump)
        if secure_windows or marker_hit or cashier:
            reason = secure_windows[0] if secure_windows else (cashier or output.strip())
            print(f"🔒 Sensitive screen, handing over to the user: {reason}")
            _consecutive_failures = 0
            return _create_fallback_screenshot(is_sensitive=True, takeover_reason=reason)

        # 系统权限弹窗：照常截图给模型看，但标记为需要用户接管（见 agent._execute_step）
        permission_dialog = _find_focused_component(window_dump, PERMISSION_DIALOG_PATTERNS)

        if result.returncode != 0:
            # 退出码本身不能说明是不是敏感页面：不同机型在安全页面上有的返回 0、有的返回非 0。
            # 走到这里说明上面的安全窗口/特征串/收银台都没命中。没有图可用来触发图层检查，
            # 所以直接查一次图层（只在失败时多一次 dumpsys）
            layer_result = _check_sensitive_layers(adb_prefix, timeout)
            if layer_result:
                _consecutive_failures = 0
                return layer_result

            # 仍未发现任何敏感页面迹象，才按真实故障处理：先记录现场，再计入连续失败次数
            _log_failure_diagnostics(adb_prefix, timeout, window_dump)
            raise RuntimeError(
                f"screencap failed (exit {result.returncode}): {output.strip()}"
            )

        # Pull screenshot to local temp path
        subprocess.run(           #直接检查本地文件是否真的存在判断是否图像拉取成功，所以这里不需要用到 CompletedProcess，返回值就没被变量接收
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

        # 安全图层（SurfaceView.setSecure、DRM 受保护内容）不是窗口标志，上面的窗口检查查不到，
        # 截图里只表现为一块纯黑区域。图里有较大的纯黑区域时，再查 SurfaceFlinger 的图层属性
        if _has_large_pure_black_area(img):
            layer_result = _check_sensitive_layers(adb_prefix, timeout)
            if layer_result:
                img.close()
                os.remove(temp_path)
                _consecutive_failures = 0
                return layer_result

        buffered = BytesIO()
        img.save(buffered, format="PNG")
        base64_data = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # Cleanup
        os.remove(temp_path)        #如果在 os.remove 之前抛了异常，比如Image.open()出错，临时文件就会留在磁盘上。建议用 try/finally 保证文件一定被删除。

        _consecutive_failures = 0
        if permission_dialog:
            print(f"🔐 System permission dialog, handing over to the user: {permission_dialog}")
            return Screenshot(
                base64_data=base64_data, width=width, height=height, is_sensitive=False,
                takeover_reason=permission_dialog, takeover_kind="permission",
            )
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

def _dump_window_state(adb_prefix: list, timeout: int) -> str:
    """Return the output of `dumpsys window`, or "" if it fails.

    On failure the checks below find nothing, so the caller falls back to
    the plain screencap result.
    """
    try:
        return subprocess.run(
            adb_prefix + ["shell", "dumpsys", "window"],
            capture_output=True,
            text=True,
            timeout=timeout,
        ).stdout
    except Exception:
        return ""

def _find_lock_state(window_dump: str) -> str | None:
    """Return why the device cannot be used right now (screen off / locked), or None.

    Reads the PhoneWindowManager part of `dumpsys window`:
      - screen off: "interactiveState=INTERACTIVE_STATE_SLEEP" (KeyguardServiceDelegate)
        or "mAwake=false"
      - locked: KeyguardServiceDelegate "showing=true", and not occluded
        ("showingAndNotOccluded=false" means an activity shown over the lock
        screen, e.g. alarm, camera, incoming call, which is not treated as locked).
        ROMs without the "showing=" line fall back to "isStatusBarKeyguard=true"
        (Android 10 and earlier).
    "showingAndNotOccluded" alone is not enough: on Honor Android 10 it stays
    true after unlocking while "showing" correctly turns false.
    Checked on Android 10 (Honor). Returns None if the dump is empty or has
    none of these fields, so an unknown format never blocks the task.
    """
    if "interactiveState=INTERACTIVE_STATE_SLEEP" in window_dump or "mAwake=false" in window_dump:
        return "screen off"
    # 行首匹配，避免命中 mShowingDream= 之类的字段
    showing = re.search(r"^\s*showing=(true|false)\s*$", window_dump, re.MULTILINE)
    if showing:
        locked = showing.group(1) == "true" and "showingAndNotOccluded=false" not in window_dump
    else:
        locked = "isStatusBarKeyguard=true" in window_dump
    return "lock screen" if locked else None

# 匹配 "u0 com.pkg/com.pkg.SomeActivity" 这样的组件名
_COMPONENT_RE = re.compile(r"\bu\d+ ([\w.$]+/[\w.$]+)")

def _find_cashier_activity(window_dump: str) -> str | None:
    """Return the focused component if it matches CASHIER_ACTIVITY_PATTERNS."""
    return _find_focused_component(window_dump, CASHIER_ACTIVITY_PATTERNS)

def _find_focused_component(window_dump: str, patterns: tuple[str, ...]) -> str | None:
    """Return the focused component if its lowercased name contains any of patterns.

    Looks at both mFocusedApp (the focused activity, still set when the
    notification shade has focus) and mCurrentFocus (the focused window).
    """
    for line in window_dump.splitlines():
        if "mFocusedApp=" not in line and "mCurrentFocus=" not in line:
            continue
        for component in _COMPONENT_RE.findall(line):
            if any(p in component.lower() for p in patterns):
                return component
    return None

def _find_secure_windows(window_dump: str) -> list[str]:
    """Return the names of on-screen windows that have FLAG_SECURE set.

    Uses the "WINDOW MANAGER WINDOWS" section of `dumpsys window`, where each
    window starts with a "  Window #N Window{... name}:" line, its flags are
    on a "fl=..." line (FLAG_SECURE is printed as the token "SECURE") and
    "isOnScreen=true" marks it as shown. Any secure window on screen makes
    SurfaceFlinger refuse the capture, not only the focused one.
    """
    # 只取窗口列表这一节，避免后面其他节的内容混进最后一个窗口
    section = window_dump.split("WINDOW MANAGER WINDOWS", 1)[-1] if "WINDOW MANAGER WINDOWS" in window_dump else ""
    section = section.split("\nWINDOW MANAGER ", 1)[0]

    secure = []
    # 按 "  Window #" 切成每个窗口一段
    for block in section.split("\n  Window #")[1:]:
        flags = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("fl="):
                flags = stripped[3:].rstrip("}").split()
                break
        if "SECURE" not in flags:
            continue
        # 只有明确标着 isOnScreen=false（不在屏幕上）的安全窗口才跳过。
        # isOnScreen=true 或字段缺失（不同 ROM 格式不一）都不跳过，按可见处理，
        # 宁可判成敏感页面也不盲操作
        if "isOnScreen=false" in block:
            continue
        # 首行形如 "6 Window{52ae7bc u0 StatusBar}:"，去掉前面的窗口序号
        name = re.sub(r"^\d+\s+", "", block.splitlines()[0].strip().rstrip(":"))
        secure.append(name)
    return secure

PURE_BLACK_LEVEL = 2          # 安全图层被系统涂成纯黑 (0,0,0)；深色主题背景一般不是纯黑，留一点余量即可
PURE_BLACK_MIN_FRACTION = 0.05  # 纯黑像素占整张图 5% 以上才去查图层，避免每张图都多一次 dumpsys

def _has_large_pure_black_area(img: Image.Image) -> bool:
    """True if at least PURE_BLACK_MIN_FRACTION of the pixels are pure black.

    Only a cheap trigger for the SurfaceFlinger check below, not a verdict:
    AMOLED-style dark themes also have pure black areas, so the decision
    is left to the layer flags.
    """
    histogram = img.convert("L").histogram()
    total = sum(histogram)
    return total > 0 and sum(histogram[: PURE_BLACK_LEVEL + 1]) / total >= PURE_BLACK_MIN_FRACTION

# layer_state_t::eLayerSecure，图层 flags 中的"安全"位
_LAYER_SECURE_FLAG = 0x80
_LAYER_HEADER_RE = re.compile(r"^\+ \w*Layer \((.*)\)")
_VISIBLE_REGION_RE = re.compile(r"Region VisibleRegion \(this=\w+ count=(\d+)\)")
_LAYER_FLAGS_RE = re.compile(r"\bflags=0x([0-9a-fA-F]+)")

def _check_sensitive_layers(adb_prefix: list, timeout: int) -> Screenshot | None:
    """Turn visible secure/protected layers into a sensitive fallback Screenshot.

    A secure layer (password keyboard, secure SurfaceView) is a payment/
    password-style page: hand it over to the user. A layer that only holds
    DRM content (e.g. a playing film) is merely unreadable: mark the screen
    sensitive so the model is not shown it, but do not ask for a takeover.
    Returns None if neither is on screen.
    """
    secure_layers, protected_layers = _find_secure_layers(adb_prefix, timeout)
    if secure_layers:
        print(f"🔒 Secure layer on screen, handing over to the user: {secure_layers}")
        return _create_fallback_screenshot(is_sensitive=True, takeover_reason=secure_layers[0])
    if protected_layers:
        print(f"🎬 DRM-protected layer on screen, no screenshot this step: {protected_layers}")
        return _create_fallback_screenshot(is_sensitive=True)
    return None

def _find_secure_layers(adb_prefix: list, timeout: int) -> tuple[list[str], list[str]]:
    """Return (secure, protected): names of visible secure and DRM-protected layers.

    Parses the layer list of `dumpsys SurfaceFlinger`: each layer starts with
    a "+ BufferLayer (name)" style line and is shown when its "Region
    VisibleRegion (... count=N)" has N > 0. A layer is secure when its flags
    have eLayerSecure (0x80) or it says "isSecure=true", and protected when it
    holds DRM content ("isProtected=1"); a layer that is both counts as secure.
    The format was checked on Android 10 (a real Alipay password page shows
    flags=0x00000080); a layer without a VisibleRegion line is treated as
    visible. Returns ([], []) if dumpsys fails.
    """
    try:
        dump = subprocess.run(
            adb_prefix + ["shell", "dumpsys", "SurfaceFlinger"],
            capture_output=True,
            text=True,
            timeout=timeout,
        ).stdout
    except Exception:
        return [], []

    secure: list[str] = []
    protected: list[str] = []
    name = None
    block: list[str] = []

    def check(name: str | None, block: list[str]) -> None:
        if name is None:
            return
        text = "\n".join(block)
        visible = _VISIBLE_REGION_RE.search(text)
        if visible and visible.group(1) == "0":
            return
        flags = _LAYER_FLAGS_RE.search(text)
        if (flags and int(flags.group(1), 16) & _LAYER_SECURE_FLAG) or "isSecure=true" in text:
            secure.append(name)
        elif "isProtected=1" in text:
            protected.append(name)

    for line in dump.splitlines():
        header = _LAYER_HEADER_RE.match(line)
        if header:
            check(name, block)
            name, block = header.group(1), []
        elif name is not None:
            # 图层列表之后是其他节（以非缩进、非 "+" 开头的行），到此为止
            if line and not line.startswith((" ", "+")):
                check(name, block)
                name, block = None, []
            else:
                block.append(line)
    check(name, block)
    return secure, protected

def _log_failure_diagnostics(adb_prefix: list, timeout: int, window_dump: str) -> None:
    """Print the focused window and recent logcat lines when screencap fails.

    Only for diagnosing failures that are not explained by a secure window;
    errors here are swallowed so they never mask the original screencap error.
    """
    try:
        focus = [
            line.strip()
            for line in window_dump.splitlines()
            if "mCurrentFocus" in line or "mFocusedApp" in line
        ]
        print("🔎 screencap failure diagnostics - focused window:")
        for line in focus[:4]:
            print(f"    {line}")

        logcat = subprocess.run(
            adb_prefix + ["logcat", "-d", "-v", "time", "-t", "50"],
            capture_output=True,
            text=True,
            timeout=timeout,
        ).stdout
        print("🔎 screencap failure diagnostics - last 50 logcat lines:")
        for line in logcat.splitlines():
            print(f"    {line}")
    except Exception as diag_error:
        print(f"🔎 screencap failure diagnostics unavailable: {diag_error}")

def _create_fallback_screenshot(
    is_sensitive: bool, error: str | None = None, takeover_reason: str | None = None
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
        takeover_reason=takeover_reason,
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
