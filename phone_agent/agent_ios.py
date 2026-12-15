"""iOS PhoneAgent class for orchestrating iOS phone automation."""

import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from phone_agent.actions.handler import parse_action
from phone_agent.actions.handler_ios import ActionResult, IOSActionHandler
from phone_agent.config import get_messages, get_system_prompt
from phone_agent.config.i18n import get_message
from phone_agent.model import ModelClient, ModelConfig
from phone_agent.model.client import MessageBuilder
from phone_agent.search import SearchConfig
from phone_agent.xctest import XCTestConnection, get_current_app, get_screenshot


@dataclass
class IOSAgentConfig:
    """Configuration for the iOS PhoneAgent."""

    max_steps: int = 100
    # Consecutive unparseable model outputs fed back for a retry before the
    # task ends; each retry uses a step (see AgentConfig.max_parse_retries)
    max_parse_retries: int = 2
    wda_url: str = "http://localhost:8100"
    session_id: str | None = None
    device_id: str | None = None  # iOS device UDID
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


class IOSPhoneAgent:
    """
    AI-powered agent for automating iOS phone interactions.

    The agent uses a vision-language model to understand screen content
    and decide on actions to complete user tasks via WebDriverAgent.

    Args:
        model_config: Configuration for the AI model.
        agent_config: Configuration for the iOS agent behavior.
        confirmation_callback: Optional callback for sensitive action confirmation.
        takeover_callback: Optional callback for takeover requests.

    Example:
        >>> from phone_agent.agent_ios import IOSPhoneAgent, IOSAgentConfig
        >>> from phone_agent.model import ModelConfig
        >>>
        >>> model_config = ModelConfig(base_url="http://localhost:8000/v1")
        >>> agent_config = IOSAgentConfig(wda_url="http://localhost:8100")
        >>> agent = IOSPhoneAgent(model_config, agent_config)
        >>> agent.run("Open Safari and search for Apple")
    """

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        agent_config: IOSAgentConfig | None = None,
        confirmation_callback: Callable[[str], bool] | None = None,
        takeover_callback: Callable[[str], None] | None = None,
    ):
        self.model_config = model_config or ModelConfig()
        self.agent_config = agent_config or IOSAgentConfig()

        self.model_client = ModelClient(self.model_config)

        # Initialize WDA connection and create session if needed
        self.wda_connection = XCTestConnection(wda_url=self.agent_config.wda_url)

        # Auto-create session if not provided
        if self.agent_config.session_id is None:
            success, session_id = self.wda_connection.start_wda_session()
            if success and session_id != "session_started":
                self.agent_config.session_id = session_id
                if self.agent_config.verbose:
                    print(f"✅ Created WDA session: {session_id}")
            elif self.agent_config.verbose:
                print(f"⚠️  Using default WDA session (no explicit session ID)")

        self.action_handler = IOSActionHandler(
            wda_url=self.agent_config.wda_url,
            session_id=self.agent_config.session_id,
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

        # Capture current screen state
        screenshot = get_screenshot(
            wda_url=self.agent_config.wda_url,
            session_id=self.agent_config.session_id,
            device_id=self.agent_config.device_id,
        )
        current_app = get_current_app(
            wda_url=self.agent_config.wda_url, session_id=self.agent_config.session_id
        )

        extra_screen_info: dict[str, Any] = {}
        # Tell the model if its previous action failed. Without this it only
        # sees the new screenshot and tends to repeat the same failing action.
        if self._last_action_error:
            extra_screen_info["last_action_status"] = "failed"
            extra_screen_info["last_action_error"] = self._last_action_error
            self._last_action_error = None  # report each failure only once

        # Output of the previous action that the screen does not show (Search results)
        if self._last_observation:
            extra_screen_info.update(self._last_observation)
            self._last_observation = None

        # Build messages
        if is_first:
            self._context.append(
                MessageBuilder.create_system_message(self.agent_config.system_prompt)
            )

            screen_info = MessageBuilder.build_screen_info(current_app, **extra_screen_info)
            text_content = f"{user_prompt}\n\n{screen_info}"

            self._context.append(
                MessageBuilder.create_user_message(
                    text=text_content, image_base64=screenshot.base64_data
                )
            )
        else:
            screen_info = MessageBuilder.build_screen_info(current_app, **extra_screen_info)
            text_content = f"** Screen Info **\n\n{screen_info}"

            self._context.append(
                MessageBuilder.create_user_message(
                    text=text_content, image_base64=screenshot.base64_data
                )
            )

        # Get model response
        try:
            response = self.model_client.request(self._context)
        except Exception as e:
            if self.agent_config.verbose:
                traceback.print_exc()
            return StepResult(
                success=False,
                finished=True,
                action=None,
                thinking="",
                message=f"Model error: {e}",
            )

        # Parse action from response. An unparseable output is not turned into
        # finish(...) (that would end the task as a success): the step fails,
        # the error is fed back and the model retries, up to max_parse_retries.
        action: dict[str, Any] | None
        try:
            action = parse_action(response.action)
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
            msgs = get_messages(self.agent_config.lang)
            print("\n" + "=" * 50)
            print(f"💭 {msgs['thinking']}:")
            print("-" * 50)
            print(response.thinking)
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
                result = self.action_handler.execute(
                    action, screenshot.width, screenshot.height
                )
            except Exception as e:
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

        if finished and self.agent_config.verbose:
            msgs = get_messages(self.agent_config.lang)
            if is_model_finish:
                print("\n" + "🎉 " + "=" * 48)
                print(f"✅ {msgs['task_completed']}: {message or msgs['done']}")
            else:
                reason = "parse_error" if action is None else "action_error"
                print("\n" + "=" * 50)
                print(f"❌ Task stopped ({reason}): {message}")
            print("=" * 50 + "\n")

        return StepResult(
            success=result.success,
            finished=finished,
            action=action,
            thinking=response.thinking,
            message=message,
        )

    @property
    def context(self) -> list[dict[str, Any]]:
        """Get the current conversation context."""
        return self._context.copy()

    @property
    def step_count(self) -> int:
        """Get the current step count."""
        return self._step_count
