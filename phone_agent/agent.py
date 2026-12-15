"""Main PhoneAgent class for orchestrating phone automation."""

import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from phone_agent.actions import ActionHandler
from phone_agent.actions.handler import ActionResult, parse_action
from phone_agent.config import get_messages, get_system_prompt
from phone_agent.config.i18n import get_message
from phone_agent.device_factory import get_device_factory
from phone_agent.model import ModelClient, ModelConfig
from phone_agent.model.client import MessageBuilder
from phone_agent.recorder import TrajectoryRecorder
from phone_agent.search import SearchConfig
#model包的 __init__.py 只显式地把 ModelClient 和 ModelConfig 从 client.py 里"提升"到了 phone_agent.model 这个包的命名空间下，并没有包含 MessageBuilder。
#Python 的包导入机制中，子模块（client.py）里定义的名字并不会自动出现在父包（model）的命名空间里，除非父包的 __init__.py 显式 import 了它


# 没有截图（敏感页面或截图失败）时仍允许执行的动作：它们不依赖屏幕坐标或输入框内容。
# Tap/Swipe/Type/Long Press/Double Tap 等在看不见屏幕时会被拦截，避免在支付页等处盲点、盲输
BLIND_SAFE_ACTIONS = ("Back", "Home", "Wait", "Launch", "Take_over", "Note", "Call_API", "Interact", "Search")


@dataclass
class AgentConfig:
    """Configuration for the PhoneAgent."""

    max_steps: int = 100
    # 模型输出无法解析成动作时，把错误反馈给模型重试；连续失败超过这个次数才结束任务。
    # 每次重试都会占用一步（计入 max_steps）
    max_parse_retries: int = 2
    device_id: str | None = None
    lang: str = "cn"
    system_prompt: str | None = None
    verbose: bool = True
    # Search action (web search); default reads ZHIPU_API_KEY from the environment
    search: SearchConfig = field(default_factory=SearchConfig)

    def __post_init__(self):
        if self.system_prompt is None:
            self.system_prompt = get_system_prompt(self.lang)


@dataclass
class StepResult:
    """Result of a single agent step."""

    success: bool
    finished: bool
    action: dict[str, Any] | None
    thinking: str
    message: str | None = None


class PhoneAgent:
    """
    AI-powered agent for automating Android phone interactions.

    The agent uses a vision-language model to understand screen content
    and decide on actions to complete user tasks.

    Args:
        model_config: Configuration for the AI model.
        agent_config: Configuration for the agent behavior.
        confirmation_callback: Optional callback for sensitive action confirmation.
        takeover_callback: Optional callback for takeover requests. Must block
            until the user has finished on the phone: the agent takes a new
            screenshot as soon as it returns.
        recorder: Optional TrajectoryRecorder; when given, every step
            (screenshot, prompt text, model output, result) is saved for
            building fine-tuning data.

    Example:
        >>> from phone_agent import PhoneAgent
        >>> from phone_agent.model import ModelConfig
        >>>
        >>> model_config = ModelConfig(base_url="http://localhost:8000/v1")
        >>> agent = PhoneAgent(model_config)
        >>> agent.run("Open WeChat and send a message to John")
    """

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        agent_config: AgentConfig | None = None,
        confirmation_callback: Callable[[str], bool] | None = None,
        takeover_callback: Callable[[str], None] | None = None,
        recorder: TrajectoryRecorder | None = None,
    ):
        self.model_config = model_config or ModelConfig()
        self.agent_config = agent_config or AgentConfig()
        self.recorder = recorder

        self.model_client = ModelClient(self.model_config)
        self.action_handler = ActionHandler(
            device_id=self.agent_config.device_id,
            confirmation_callback=confirmation_callback,
            takeover_callback=takeover_callback,
            lang=self.agent_config.lang,
            search_config=self.agent_config.search,
        )

        self._context: list[dict[str, Any]] = []
        self._step_count = 0
        self._last_action_error: str | None = None
        self._last_observation: dict[str, Any] | None = None
        self._parse_failures = 0  # consecutive unparseable model outputs

    def run(self, task: str) -> str:
        """
        Run the agent to complete a task.

        Args:
            task: Natural language description of the task.

        Returns:
            Final message from the agent.
        """
        self._context = []
        self._step_count = 0
        self._last_action_error = None
        self._last_observation = None
        self._parse_failures = 0

        # First step with user prompt
        result = self._execute_step(task, is_first=True)

        if result.finished:
            return result.message or "Task completed"

        # Continue until finished or max steps reached
        while self._step_count < self.agent_config.max_steps:
            result = self._execute_step(is_first=False)

            if result.finished:
                return result.message or "Task completed"

        if self.recorder:
            self.recorder.end_episode("max_steps", "Max steps reached")
        return "Max steps reached"

    def step(self, task: str | None = None) -> StepResult:
        """
        Execute a single step of the agent.

        Useful for manual control or debugging.

        Args:
            task: Task description (only needed for first step).

        Returns:
            StepResult with step details.
        """
        is_first = len(self._context) == 0

        if is_first and not task:
            raise ValueError("Task is required for the first step")

        return self._execute_step(task, is_first)

    def reset(self) -> None:
        """Reset the agent state for a new task."""
        if self.recorder:
            self.recorder.end_episode("interrupted")  # no-op if the episode already ended
        self._context = []
        self._step_count = 0
        self._last_action_error = None
        self._last_observation = None
        self._parse_failures = 0

    def _execute_step(
        self, user_prompt: str | None = None, is_first: bool = False
    ) -> StepResult:
        """Execute a single step of the agent loop."""
        self._step_count += 1
        if is_first and self.recorder:
            self.recorder.start_episode(user_prompt, self.agent_config.system_prompt)

        # Capture current screen state
        device_factory = get_device_factory()
        try:
            screenshot = device_factory.get_screenshot(self.agent_config.device_id)

            # 敏感页面（支付、密码等，识别规则见 adb/screenshot.py）：不问模型，直接交给用户
            # 手动完成或取消，完成后重新截图。只接管一次：用户回来后仍停在敏感页面，就交给模型，
            # 此时看不到屏幕，只能用 Back/Home/Take_over/finish 等（见 BLIND_SAFE_ACTIONS）
            # 系统权限弹窗（takeover_kind="permission"）同样先交给用户，但截图照常发给模型
            # 锁屏/熄屏（takeover_kind="locked"）例外：不限次数，一直等到解锁才往下走
            takeover_page = getattr(screenshot, "takeover_reason", None)
            takeover_kind = getattr(screenshot, "takeover_kind", "sensitive")
            if takeover_page:
                self.action_handler.takeover_callback(
                    get_message(f"{takeover_kind}_takeover", self.agent_config.lang).format(page=takeover_page)
                )
                screenshot = device_factory.get_screenshot(self.agent_config.device_id)
                # 锁屏/熄屏：模型看不到屏幕，也不能代为解锁，交给它只会浪费步数。只要还检测到
                # 锁屏就继续等用户解锁，不把这一步交给模型（Ctrl+C 可中断任务）
                while (
                    getattr(screenshot, "takeover_kind", None) == "locked"
                    and getattr(screenshot, "takeover_reason", None)
                ):
                    self.action_handler.takeover_callback(
                        get_message("locked_still", self.agent_config.lang).format(
                            page=getattr(screenshot, "takeover_reason", None)
                        )
                    )
                    screenshot = device_factory.get_screenshot(self.agent_config.device_id)

            current_app = device_factory.get_current_app(self.agent_config.device_id)
        except Exception as e:
            # get_current_app fails fast (raises) instead of silently
            # falling back to a guessed app name, and repeated screenshot
            # failures raise too (see adb/screenshot.py) — surface both as a
            # clean StepResult instead of an unhandled crash out of run()/step().
            if self.agent_config.verbose:
                traceback.print_exc()
            if self.recorder:
                self.recorder.end_episode("device_error", f"Device error: {e}")
            return StepResult(
                success=False,
                finished=True,
                action=None,
                thinking="",
                message=f"Device error: {e}",
            )

        # Screenshot capture can fail without raising (see adb/screenshot.py);
        # when that happens, tell the model directly via text instead of
        # silently sending a black/meaningless placeholder image.
        extra_screen_info: dict[str, Any] = {}
        # hdc 的 Screenshot 没有 error 字段，用 getattr 兼容
        screenshot_error = getattr(screenshot, "error", None)
        if screenshot.is_sensitive:
            extra_screen_info["screenshot_status"] = "blocked_sensitive_screen"
            extra_screen_info["screenshot_note"] = (
                "No screenshot is shown this step: the current screen is "
                "sensitive (e.g. a payment or password page) or shows "
                "protected content."
            )
        elif getattr(screenshot, "takeover_kind", None) == "locked" and getattr(screenshot, "takeover_reason", None):
            # 用户接管回来后仍是锁屏/熄屏
            extra_screen_info["screenshot_status"] = "device_locked"
            extra_screen_info["screenshot_note"] = (
                "No screenshot is shown this step: the phone screen is off or "
                "locked. Do not try to unlock it; hand it to the user with Take_over."
            )
        elif screenshot_error:
            extra_screen_info["screenshot_status"] = "capture_failed"
            extra_screen_info["screenshot_error"] = screenshot_error

        if takeover_page:
            extra_screen_info["manual_takeover"] = get_message(
                f"{takeover_kind}_taken_over", self.agent_config.lang
            ).format(page=takeover_page)

        # 这一步看不到屏幕：告诉模型只能用哪些动作（执行前还会再拦一次，见下方）
        is_blind = screenshot.is_sensitive or bool(screenshot_error) or not screenshot.base64_data
        if is_blind:
            extra_screen_info["allowed_actions_without_screenshot"] = list(BLIND_SAFE_ACTIONS) + ["finish"]

        # Tell the model if its previous action failed. Without this it only
        # sees the new screenshot and tends to repeat the same failing action.
        if self._last_action_error:
            extra_screen_info["last_action_status"] = "failed"
            extra_screen_info["last_action_error"] = self._last_action_error
            self._last_action_error = None  # report each failure only once

        # Output of the previous action that the screen does not show, e.g.
        # Search results (search_query/search_results). Shown once; the text
        # then stays in the conversation history like any other Screen Info.
        if self._last_observation:
            extra_screen_info.update(self._last_observation)
            self._last_observation = None

        # Build messages
        if is_first:
            self._context.append(
                MessageBuilder.create_system_message(self.agent_config.system_prompt)
            )

            screen_info = MessageBuilder.build_screen_info(
                current_app, **extra_screen_info
            )
            text_content = f"{user_prompt}\n\n{screen_info}"

            self._context.append(
                MessageBuilder.create_user_message(
                    text=text_content, image_base64=screenshot.base64_data  #针对根据指定app_name打开操作前的图片处理，简化为只需要包含text content，但其实这里只多传一张截图，貌似没有必要去掉
                )
            )
        else:
            screen_info = MessageBuilder.build_screen_info(
                current_app, **extra_screen_info
            )
            text_content = f"** Screen Info **\n\n{screen_info}"

            self._context.append(
                MessageBuilder.create_user_message(
                    text=text_content, image_base64=screenshot.base64_data
                )
            )

        # Get model response
        try:
            msgs = get_messages(self.agent_config.lang)
            print("\n" + "=" * 50)
            print(f"💭 {msgs['thinking']}:")
            print("-" * 50)
            response = self.model_client.request(self._context)  #对模型原始回复进行处理,返回ModelResponse对象，里面包含 thinking 和 action 两个字段
            print("🔍 RAW RESPONSE:", response.raw_content)
        except Exception as e:
            if self.agent_config.verbose:
                traceback.print_exc()
            if self.recorder:
                self.recorder.end_episode("model_error", f"Model error: {e}")
            return StepResult(
                success=False,
                finished=True,
                action=None,
                thinking="",
                message=f"Model error: {e}",
            )

        # Parse action from response
        # 解析失败时不再伪造成 finish（那样会被当成正常结束、success=True）：这一步记为失败，
        # 把错误反馈给模型让它下一步重新输出；连续失败超过 max_parse_retries 次才结束任务
        action: dict[str, Any] | None
        try:
            action = parse_action(response.action)  #进一步处理response的ModelResponse对象，提取出action字段，返回一个字典
            parse_error = None
            self._parse_failures = 0
        except ValueError as e:
            if self.agent_config.verbose:
                traceback.print_exc()
            action = None
            parse_error = str(e)
            self._parse_failures += 1

        if self.agent_config.verbose:
            # Print thinking process
            print("-" * 50)
            print(f"🎯 {msgs['action']}:")
            if action is not None:
                print(json.dumps(action, ensure_ascii=False, indent=2))
            else:
                print(
                    f"⚠️  Unparseable action ({self._parse_failures}/"
                    f"{self.agent_config.max_parse_retries + 1}): {parse_error}"
                )
            print("=" * 50 + "\n")

        # Remove image from context to save space
        self._context[-1] = MessageBuilder.remove_images_from_message(self._context[-1])

        # Execute action
        if action is None:
            result = ActionResult(
                success=False,
                should_finish=self._parse_failures > self.agent_config.max_parse_retries,
                message=get_message("err_parse_action", self.agent_config.lang).format(
                    detail=parse_error
                ),
            )
        else:
            try:
                if is_blind and self._is_blind_unsafe(action):
                    result = self._block_blind_action(action)
                else:
                    result = self.action_handler.execute(
                        action, screenshot.width, screenshot.height
                    )
            except Exception as e:  # execute() 内部已吞掉动作执行的异常，这里只是防御性兜底
                if self.agent_config.verbose:
                    traceback.print_exc()
                result = ActionResult(
                    success=False, should_finish=True, message=f"Action error: {e}"
                )

        # Add assistant response to context
        self._context.append(
            MessageBuilder.create_assistant_message(
                f"<think>{response.thinking}</think><answer>{response.action}</answer>"
            )
        )

        # Check if finished: the model's own finish(...), or a result that ends
        # the task (unknown action type, too many parse failures, action error)
        is_model_finish = action is not None and action.get("_metadata") == "finish"
        finished = is_model_finish or result.should_finish

        # Remember a failed (but not task-ending) action for the next step's screen_info
        if not result.success and not finished:
            self._last_action_error = result.message or "Action failed"
        if result.observation and not finished:
            self._last_observation = result.observation

        message = result.message or (action or {}).get("message")

        # Episode status: "finished" only when the model itself called finish(...)
        if is_model_finish:
            end_status = "finished"
        elif action is None:
            end_status = "parse_error"
        else:
            end_status = "action_error"

        if finished and self.agent_config.verbose:
            msgs = get_messages(self.agent_config.lang)
            if is_model_finish:
                print("\n" + "🎉 " + "=" * 48)
                print(f"✅ {msgs['task_completed']}: {message or msgs['done']}")
            else:
                print("\n" + "=" * 50)
                print(f"❌ Task stopped ({end_status}): {message}")
            print("=" * 50 + "\n")
        if self.recorder:
            self.recorder.record_step(
                user_text=text_content,
                screenshot_base64=screenshot.base64_data,
                width=screenshot.width,
                height=screenshot.height,
                current_app=current_app,
                thinking=response.thinking,
                action=response.action,
                raw_response=response.raw_content,
                parsed_action=action,
                success=result.success,
                message=message,
                finished=finished,
            )
            if finished:
                self.recorder.end_episode(end_status, message)

        return StepResult(
            success=result.success,
            finished=finished,
            action=action,
            thinking=response.thinking,
            message=message,
        )

    @staticmethod
    def _is_blind_unsafe(action: dict[str, Any]) -> bool:
        """True for a 'do' action that needs to see the screen (Tap, Type, Swipe, ...)."""
        return action.get("_metadata") == "do" and action.get("action") not in BLIND_SAFE_ACTIONS

    def _block_blind_action(self, action: dict[str, Any]) -> ActionResult:
        """Stand in for an action the model tried to run without a screenshot.

        The action is never sent to the device; the model is told it was
        blocked and which actions are still allowed. Handing a sensitive page
        to the user happens earlier, before the model is asked (see
        takeover_reason in _execute_step), so this only blocks. Repeated
        capture failures end the task in adb/screenshot.py.
        """
        action_name = action.get("action")
        print(f"🛑 Blocked {action_name}: no screenshot this step")
        return ActionResult(
            success=False,
            should_finish=False,
            message=get_message("err_blind_action_blocked", self.agent_config.lang).format(
                action=action_name, allowed=", ".join(BLIND_SAFE_ACTIONS + ("finish",))
            ),
        )

    @property
    def context(self) -> list[dict[str, Any]]:
        """Get the current conversation context."""
        return self._context.copy()

    @property
    def step_count(self) -> int:
        """Get the current step count."""
        return self._step_count
