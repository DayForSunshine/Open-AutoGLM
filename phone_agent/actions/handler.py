"""Action handler for processing AI model outputs."""

import ast
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable

from phone_agent.config.i18n import get_message
from phone_agent.config.timing import TIMING_CONFIG
from phone_agent.device_factory import get_device_factory
from phone_agent.errors import DeviceCommandError
from phone_agent.search import SearchConfig, run_search


@dataclass
class ActionResult:
    """Result of an action execution."""

    success: bool
    should_finish: bool
    message: str | None = None
    requires_confirmation: bool = False
    # Extra keys for the next step's Screen Info (e.g. Search results);
    # the agent shows them to the model once, right after the action.
    observation: dict[str, Any] | None = None


class InvalidActionArgs(ValueError):
    """The model's action has missing/malformed arguments (e.g. element=[500]).

    Carries an i18n message key plus its parameters rather than a finished
    sentence, so the handler can render it in the agent's language.
    """

    def __init__(self, message_key: str, **params: Any):
        self.message_key = message_key
        self.params = params
        super().__init__(self.render("en"))

    def render(self, lang: str) -> str:
        return get_message(self.message_key, lang).format(**self.params)


def _parse_point(action: dict, key: str) -> tuple[float, float]:
    """Validate a 0-1000 relative point argument such as element=[x, y]."""
    value = action.get(key)
    if value is None:
        raise InvalidActionArgs("arg_missing_point", key=key)
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        raise InvalidActionArgs("arg_bad_point", key=key, value=repr(value))
    if not all(0 <= v <= 1000 for v in value):
        raise InvalidActionArgs("arg_point_out_of_range", key=key, value=list(value))
    return value[0], value[1]


class ActionHandler:
    """
    Handles execution of actions from AI model output.

    Args:
        device_id: Optional ADB device ID for multi-device setups.
        confirmation_callback: Optional callback for sensitive action confirmation.
            Should return True to proceed, False to cancel.
        takeover_callback: Optional callback for takeover requests (login, captcha,
            sensitive pages, permission dialogs, lock screen). Must block until
            the user has finished on the phone: the agent takes a new screenshot
            as soon as it returns.
        lang: Language of the error messages fed back to the model
            ('cn' or 'en'), normally AgentConfig.lang.
        search_config: Settings for the Search action (web search); defaults
            to SearchConfig(), which reads ZHIPU_API_KEY from the environment.
    """

    def __init__(
        self,
        device_id: str | None = None,
        confirmation_callback: Callable[[str], bool] | None = None,
        takeover_callback: Callable[[str], None] | None = None,
        lang: str = "cn",
        search_config: SearchConfig | None = None,
    ):
        self.device_id = device_id
        self.lang = lang
        self.search_config = search_config or SearchConfig()
        self.confirmation_callback = confirmation_callback or self._default_confirmation
        self.takeover_callback = takeover_callback or self._default_takeover

    def execute(
        self, action: dict[str, Any], screen_width: int, screen_height: int
    ) -> ActionResult:
        """
        Execute an action from the AI model.

        Args:
            action: The action dictionary from the model.
            screen_width: Current screen width in pixels.
            screen_height: Current screen height in pixels.

        Returns:
            ActionResult indicating success and whether to finish.
        """
        action_type = action.get("_metadata")  #将模型返回值比如do(action="Tap", element=[499,93])通过parse_action解析为{"_metadata": "do", "action": "Tap", "element": [499, 93]}，首先获取do/finish类型

        if action_type == "finish":     #只有模型自己输出的 finish(...) 会走到这里（agent.py 在解析失败/执行异常时不再伪造 finish），success=True 表示 finish 动作本身执行成功
            return ActionResult(
                success=True, should_finish=True, message=action.get("message")
            )

        if action_type != "do":  #异常分支，一般不会出现，因为parse_action已经保证了"_metadata"字段是"do"或"finish"，否则会抛ValueError。 理论上能触发它的情况 a. 模型输出里带了 _metadata 这个参数（边缘情况）：对应下面AST解析树368-372行。b. 不经过 PhoneAgent，直接调用 ActionHandler：ActionHandler 从 phone_agent/actions/init.py 导出，是公开接口。外部代码自己拼 action 字典，比如漏了 _metadata 而得到 None，或者拼错成 "Do"，再调用 execute()，就会进入这个分支。
            return ActionResult(
                success=False,
                should_finish=True, #停止执行，结束任务
                message=self._msg("err_unknown_action_type", action_type=action_type),
            )

        action_name = action.get("action")  #获取具体动作
        handler_method = self._get_handler(action_name)

        if handler_method is None:
            return ActionResult(
                success=False,
                should_finish=False,    #动作名未知，继续执行不结束任务
                message=self._msg(
                    "err_unknown_action",
                    action=action_name,
                    available=", ".join(self._handlers()),
                ),
            )

        try:
            return handler_method(action, screen_width, screen_height)  #具体方法也返回ActionResult
        except InvalidActionArgs as e:
            return ActionResult(
                success=False,
                should_finish=False,
                message=self._msg("err_invalid_args", action=action_name, detail=e.render(self.lang)),
            )
        except DeviceCommandError as e:
            return ActionResult(
                success=False,
                should_finish=False,
                message=self._msg(
                    "err_device_failed", action=action_name, detail=e.render(self.lang)
                ),
            )
        except Exception as e:
            return ActionResult(
                success=False,
                should_finish=False, #模型输出动作正确，执行时失败，继续执行不结束任务
                message=self._msg(
                    "err_action_failed",
                    action=action_name,
                    error_type=type(e).__name__,
                    detail=e,
                ),
            )

    def _msg(self, key: str, **params: Any) -> str:
        """Render an error message for the model in self.lang."""
        return get_message(key, self.lang).format(**params)

    def _get_handler(self, action_name: str) -> Callable | None:
        """Get the handler method for an action."""
        return self._handlers().get(action_name)

    def _handlers(self) -> dict[str, Callable]:
        """Map of action name -> handler method."""
        return {
            "Launch": self._handle_launch,
            "Tap": self._handle_tap,
            "Type": self._handle_type,
            "Type_Name": self._handle_type,
            "Swipe": self._handle_swipe,
            "Back": self._handle_back,
            "Home": self._handle_home,
            "Double Tap": self._handle_double_tap,
            "Long Press": self._handle_long_press,
            "Wait": self._handle_wait,
            "Take_over": self._handle_takeover,
            "Note": self._handle_note,
            "Call_API": self._handle_call_api,
            "Interact": self._handle_interact,
            "Search": self._handle_search,
        }

    def _point(
        self, action: dict, key: str, screen_width: int, screen_height: int
    ) -> tuple[int, int]:
        """Validate action[key] as a 0-1000 point and convert it to absolute pixels."""
        return self._convert_relative_to_absolute(
            _parse_point(action, key), screen_width, screen_height
        )

    def _convert_relative_to_absolute(
        self, element: list[int], screen_width: int, screen_height: int
    ) -> tuple[int, int]:
        """Convert relative coordinates (0-1000) to absolute pixels."""
        x = int(element[0] / 1000 * screen_width)
        y = int(element[1] / 1000 * screen_height)
        return x, y

    def _handle_launch(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle app launch action."""
        app_name = action.get("app")
        if not app_name:
            raise InvalidActionArgs("arg_missing_app")

        device_factory = get_device_factory()
        success = device_factory.launch_app(app_name, self.device_id)
        if success:  #返回True的准确含义是"启动命令执行成功"，而不是"应用确实已经在前台运行"；adb/设备本身失败时 launch_app 会抛 DeviceCommandError，由 execute() 的 except 转成 success=False
            return ActionResult(True, False)
        return ActionResult(False, False, self._msg("err_app_not_found", app=app_name))

    def _handle_tap(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle tap action."""
        x, y = self._point(action, "element", width, height)

        # Check for sensitive operation
        if "message" in action:
            if not self.confirmation_callback(action["message"]):  #message字段是大模型根据System prompt输出然后parse_action解析
                return ActionResult(
                    success=False,
                    should_finish=True,
                    message=self._msg("err_user_cancelled"),
                )

        device_factory = get_device_factory()
        device_factory.tap(x, y, self.device_id)
        return ActionResult(True, False)

    def _handle_type(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle text input action."""
        text = action.get("text", "")

        device_factory = get_device_factory()

        # Switch to ADB keyboard
        original_ime = device_factory.detect_and_set_adb_keyboard(self.device_id)
        time.sleep(TIMING_CONFIG.action.keyboard_switch_delay)

        try:
            # Clear existing text and type new text
            device_factory.clear_text(self.device_id)
            time.sleep(TIMING_CONFIG.action.text_clear_delay)

            # Handle multiline text by splitting on newlines
            device_factory.type_text(text, self.device_id)
            time.sleep(TIMING_CONFIG.action.text_input_delay)
        except Exception:
            # Typing failed: still put the user's keyboard back, but report
            # the typing error (re-raised below), not a secondary restore error.
            try:
                device_factory.restore_keyboard(original_ime, self.device_id)
            except Exception as restore_error:
                print(f"⚠️  Failed to restore keyboard {original_ime!r}: {restore_error}")
            raise

        # Restore original keyboard
        device_factory.restore_keyboard(original_ime, self.device_id)
        time.sleep(TIMING_CONFIG.action.keyboard_restore_delay)

        return ActionResult(True, False)

    def _handle_swipe(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle swipe action."""
        start_x, start_y = self._point(action, "start", width, height)
        end_x, end_y = self._point(action, "end", width, height)

        device_factory = get_device_factory()
        device_factory.swipe(start_x, start_y, end_x, end_y, device_id=self.device_id)
        return ActionResult(True, False)

    def _handle_back(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle back button action."""
        device_factory = get_device_factory()
        device_factory.back(self.device_id)
        return ActionResult(True, False)

    def _handle_home(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle home button action."""
        device_factory = get_device_factory()
        device_factory.home(self.device_id)
        return ActionResult(True, False)

    def _handle_double_tap(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle double tap action."""
        x, y = self._point(action, "element", width, height)
        device_factory = get_device_factory()
        device_factory.double_tap(x, y, self.device_id)
        return ActionResult(True, False)

    def _handle_long_press(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle long press action."""
        x, y = self._point(action, "element", width, height)
        device_factory = get_device_factory()
        device_factory.long_press(x, y, device_id=self.device_id)
        return ActionResult(True, False)

    def _handle_wait(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle wait action."""
        duration_str = action.get("duration", "1 seconds")
        try:
            duration = float(duration_str.replace("seconds", "").strip())
        except ValueError:
            duration = 1.0

        time.sleep(duration)
        return ActionResult(True, False)

    def _handle_takeover(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle takeover request (login, captcha, etc.)."""
        message = action.get("message", "User intervention required")
        self.takeover_callback(message)
        return ActionResult(True, False)

    def _handle_note(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle note action (placeholder for content recording)."""
        # This action is typically used for recording page content
        # Implementation depends on specific requirements
        return ActionResult(True, False)

    def _handle_call_api(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle API call action (placeholder for summarization)."""
        # This action is typically used for content summarization
        # Implementation depends on specific requirements
        return ActionResult(True, False)

    def _handle_interact(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle interaction request (user choice needed)."""
        # This action signals that user input is needed
        return ActionResult(True, False, message="User interaction required")

    def _handle_search(self, action: dict, width: int, height: int) -> ActionResult:
        """Handle web search: query the search API, no device interaction.

        Results go back to the model in the next step's Screen Info.
        """
        query = action.get("query")
        if not isinstance(query, str) or not query.strip():
            raise InvalidActionArgs("arg_missing_query")
        error, observation = run_search(query, self.search_config, self.lang)
        return ActionResult(error is None, False, message=error, observation=observation)

    def _send_keyevent(self, keycode: str) -> None:
        """Send a keyevent to the device."""
        from phone_agent.device_factory import DeviceType, get_device_factory
        from phone_agent.hdc.connection import _run_hdc_command

        device_factory = get_device_factory()

        # Handle HDC devices with HarmonyOS-specific keyEvent command
        if device_factory.device_type == DeviceType.HDC:
            hdc_prefix = ["hdc", "-t", self.device_id] if self.device_id else ["hdc"]
            
            # Map common keycodes to HarmonyOS keyEvent codes
            # KEYCODE_ENTER (66) -> 2054 (HarmonyOS Enter key code)
            if keycode == "KEYCODE_ENTER" or keycode == "66":
                _run_hdc_command(
                    hdc_prefix + ["shell", "uitest", "uiInput", "keyEvent", "2054"],
                    capture_output=True,
                    text=True,
                )
            else:
                # For other keys, try to use the numeric code directly
                # If keycode is a string like "KEYCODE_ENTER", convert it
                try:
                    # Try to extract numeric code from string or use as-is
                    if keycode.startswith("KEYCODE_"):
                        # For now, only handle ENTER, other keys may need mapping
                        if "ENTER" in keycode:
                            _run_hdc_command(
                                hdc_prefix + ["shell", "uitest", "uiInput", "keyEvent", "2054"],
                                capture_output=True,
                                text=True,
                            )
                        else:
                            # Fallback to ADB-style command for unsupported keys
                            subprocess.run(
                                hdc_prefix + ["shell", "input", "keyevent", keycode],
                                capture_output=True,
                                text=True,
                            )
                    else:
                        # Assume it's a numeric code
                        _run_hdc_command(
                            hdc_prefix + ["shell", "uitest", "uiInput", "keyEvent", str(keycode)],
                            capture_output=True,
                            text=True,
                        )
                except Exception:
                    # Fallback to ADB-style command
                    subprocess.run(
                        hdc_prefix + ["shell", "input", "keyevent", keycode],
                        capture_output=True,
                        text=True,
                    )
        else:
            # ADB devices use standard input keyevent command
            cmd_prefix = ["adb", "-s", self.device_id] if self.device_id else ["adb"]
            subprocess.run(
                cmd_prefix + ["shell", "input", "keyevent", keycode],
                capture_output=True,
                text=True,
            )

    @staticmethod
    def _default_confirmation(message: str) -> bool:
        """Default confirmation callback using console input."""
        response = input(f"Sensitive operation: {message}\nConfirm? (Y/N): ")
        return response.upper() == "Y"

    @staticmethod
    def _default_takeover(message: str) -> None:
        """Default takeover callback using console input."""
        input(f"{message}\nPress Enter after completing manual operation...")


def parse_action(response: str) -> dict[str, Any]:
    """
    Parse action from model response.

    Args:
        response: Raw response string from the model.

    Returns:
        Parsed action dictionary.

    Raises:
        ValueError: If the response cannot be parsed.
    """
    print(f"Parsing action: {response}")
    try:
        response = response.strip()
        if response.startswith('do(action="Type"') or response.startswith(
            'do(action="Type_Name"'
        ):
            text = response.split("text=", 1)[1][1:-2]  #可能会抛 IndexError：当模型输出的字符串格式不符合预期，比如缺少 text= 部分，或者引号不匹配，导致 split 后的列表长度不足。
            action = {"_metadata": "do", "action": "Type", "text": text}
            return action
        elif response.startswith("do"):
            original = response
            # Use AST parsing instead of eval for safety
            try:
                # Escape special characters (newlines, tabs, etc.) for valid Python syntax
                response = response.replace('\n', '\\n')
                response = response.replace('\r', '\\r')
                response = response.replace('\t', '\\t')

                tree = ast.parse(response, mode="eval") #会抛 SyntaxError：当模型输出的字符串不是合法的Python表达式时，比如缺少括号、引号不匹配等。
                if not isinstance(tree.body, ast.Call):
                    raise ValueError("Expected a function call") #ValueError

                call = tree.body
                # Extract keyword arguments safely
                action = {"_metadata": "do"}
                for keyword in call.keywords:
                    key = keyword.arg
                    value = ast.literal_eval(keyword.value) #会抛 ValueError：当参数值不是合法字面量时。
                    action[key] = value

                return action
            except (SyntaxError, ValueError) as e:
                # The grammar lets string arguments contain plain double quotes
                # (see phone_agent/model/grammar.py), which ast can't read.
                action = _parse_do_with_quotes(original)
                if action is None:
                    raise ValueError(f"Failed to parse do() action: {e}")
                return action #主动抛出一个新的异常（ValueError），把原始的 SyntaxError / ValueError 信息包装进新异常的消息文本里（f"...{e}" 会调用 SyntaxError.__str__() 把原始报错描述转成字符串拼进去）。

        elif response.startswith("finish"):
            action = {
                "_metadata": "finish",
                "message": response.replace("finish(message=", "")[1:-2],  
            }
        else:
            raise ValueError(f"Failed to parse action: {response}")
        return action
    except Exception as e:  #内层的376 / 384异常被再次捕获包装，甚至一路传到agent.py 里229行的 except ValueError: 才被最终处理。
        raise ValueError(f"Failed to parse action: {e}")


# do(action="X"[, key=[x,y]]...[, key="string"]) where the string is the last
# argument and runs to the final '")', so it may contain unescaped quotes.
_DO_WITH_STRING_RE = re.compile(
    r'do\(action="(?P<action>[^"]+)"'
    r'(?P<points>(?:, \w+=\[\d+,\s*\d+\])*)'
    r', (?P<key>\w+)="(?P<value>.*)"\)',
    re.DOTALL,
)
_POINT_ARG_RE = re.compile(r"(\w+)=\[(\d+),\s*(\d+)\]")


def _parse_do_with_quotes(response: str) -> dict[str, Any] | None:
    """Parse a do() action whose string argument contains plain double quotes."""
    m = _DO_WITH_STRING_RE.fullmatch(response)
    if m is None:
        return None
    action: dict[str, Any] = {"_metadata": "do", "action": m["action"]}
    for key, x, y in _POINT_ARG_RE.findall(m["points"]):
        action[key] = [int(x), int(y)]
    action[m["key"]] = m["value"]
    return action


def do(**kwargs) -> dict[str, Any]:
    """Helper function for creating 'do' actions."""
    kwargs["_metadata"] = "do"
    return kwargs


def finish(**kwargs) -> dict[str, Any]:
    """Helper function for creating 'finish' actions."""
    kwargs["_metadata"] = "finish"
    return kwargs
