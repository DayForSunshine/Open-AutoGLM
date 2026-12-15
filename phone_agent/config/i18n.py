"""Internationalization (i18n) module for Phone Agent UI messages."""

# Chinese messages
MESSAGES_ZH = {
    "thinking": "思考过程",
    "action": "执行动作",
    "task_completed": "任务完成",
    "done": "完成",
    "starting_task": "开始执行任务",
    "final_result": "最终结果",
    "task_result": "任务结果",
    "confirmation_required": "需要确认",
    "continue_prompt": "是否继续？(y/n)",
    "manual_operation_required": "需要人工操作",
    "manual_operation_hint": "请手动完成操作...",
    "press_enter_when_done": "完成后按回车继续",
    "connection_failed": "连接失败",
    "connection_successful": "连接成功",
    "step": "步骤",
    "task": "任务",
    "result": "结果",
    "performance_metrics": "性能指标",
    "time_to_first_token": "首 Token 延迟 (TTFT)",
    "time_to_thinking_end": "思考完成延迟",
    "total_inference_time": "总推理时间",
    # Action errors fed back to the model (ActionHandler / IOSActionHandler)
    "err_unknown_action_type": "未知的动作类型：{action_type}",
    "err_unknown_action": "未知动作 '{action}'，可用动作：{available}",
    "err_parse_action": (
        "上一步的输出无法解析成动作（{detail}），没有执行。"
        "请严格按格式只输出一个动作，例如 do(action=\"Tap\", element=[x,y]) 或 finish(message=\"...\")。"
    ),
    "err_invalid_args": "{action} 动作参数错误：{detail}",
    "err_device_failed": "{action} 在设备上执行失败：{detail}",
    "err_action_failed": "{action} 执行失败（{error_type}）：{detail}",
    "err_app_not_found": "找不到应用或应用未安装：{app}",
    "err_user_cancelled": "用户取消了敏感操作",
    "err_blind_action_blocked": (
        "这一步没有截图，看不到屏幕，{action} 需要根据屏幕内容操作，已被拦截、没有执行。"
        "看不到屏幕时只能用：{allowed}。"
    ),
    "sensitive_takeover": (
        "检测到支付/密码等敏感页面（{page}），Agent 不会代你操作。"
        "请在手机上手动完成或取消。"
    ),
    "sensitive_taken_over": (
        "刚才出现了支付/密码等敏感页面（{page}），已交由用户手动处理（完成或取消）。"
        "请根据当前屏幕判断结果，不要重复下单或再次发起支付。"
    ),
    "permission_takeover": (
        "检测到系统权限弹窗（{page}），是否授权由你决定，Agent 不会代你选择。"
        "请在手机上选择允许或拒绝。"
    ),
    "permission_taken_over": (
        "刚才出现了系统权限弹窗（{page}），已交由用户手动选择允许或拒绝。"
        "请根据当前屏幕继续任务；如果弹窗仍在，不要点击其中的按钮，执行 Take_over 再次交给用户。"
    ),
    "locked_takeover": (
        "手机屏幕已关闭或处于锁屏状态（{page}），Agent 不会代你解锁。"
        "请点亮屏幕并手动解锁。"
    ),
    "locked_still": (
        "仍检测到手机熄屏或锁屏（{page}），请解锁后回车。"
    ),
    "locked_taken_over": (
        "刚才手机屏幕已关闭或处于锁屏状态（{page}），已交由用户手动解锁。"
        "请根据当前屏幕继续任务；如果仍在锁屏界面，不要尝试输入密码或图案，执行 Take_over 再次交给用户。"
    ),
    "err_cmd_timeout": (
        "{tool} 命令超时（{timeout} 秒无响应），设备可能卡住或连接不稳定。"
        "可以稍后重试一次；如果持续超时，需要用户检查设备。"
    ),
    "err_device_offline": (
        "设备未连接、已离线或未授权（{tool} 报告：{detail}）。"
        "这不是动作本身的问题，重复执行无效；需要用户检查 USB/网络连接，并在手机上允许调试授权。"
    ),
    "err_wda_unreachable": (
        "无法连接 WebDriverAgent（{url}，报告：{detail}），iPhone 可能未连接或 WDA 未运行。"
        "这不是动作本身的问题，重复执行无效；需要用户检查设备连接并重新启动 WDA。"
    ),
    "err_adb_keyboard_missing": (
        "无法切换到 ADB Keyboard 输入法（当前输入法：{active_ime}），文字无法输入。"
        "设备上很可能未安装或未启用 ADB Keyboard，需要用户安装并启用后才能输入文字："
        "https://github.com/senzhk/ADBKeyBoard"
    ),
    "arg_missing_point": "缺少必需参数 {key}=[x, y]",
    "arg_bad_point": "{key} 必须是包含两个数字的 [x, y]，实际为 {value}",
    "arg_point_out_of_range": "{key} 必须使用 0-1000 的相对坐标，实际为 {value}",
    "arg_missing_app": "缺少必需参数 app=\"<应用名>\"",
    "arg_missing_query": "缺少必需参数 query=\"<搜索关键词>\"",
    "err_search_no_key": (
        "联网搜索未启用（没有配置智谱 API Key），Search 不可用，重试也不会成功。"
        "请改用手机上的浏览器或App查找信息。"
    ),
    "err_search_failed": "联网搜索失败：{detail}。可以稍后换关键词重试一次，或改用手机上的App查找。",
    "search_no_results": "没有搜到结果，可以换更简短或不同的关键词重试。",
}

# English messages
MESSAGES_EN = {
    "thinking": "Thinking",
    "action": "Action",
    "task_completed": "Task Completed",
    "done": "Done",
    "starting_task": "Starting task",
    "final_result": "Final Result",
    "task_result": "Task Result",
    "confirmation_required": "Confirmation Required",
    "continue_prompt": "Continue? (y/n)",
    "manual_operation_required": "Manual Operation Required",
    "manual_operation_hint": "Please complete the operation manually...",
    "press_enter_when_done": "Press Enter when done",
    "connection_failed": "Connection Failed",
    "connection_successful": "Connection Successful",
    "step": "Step",
    "task": "Task",
    "result": "Result",
    "performance_metrics": "Performance Metrics",
    "time_to_first_token": "Time to First Token (TTFT)",
    "time_to_thinking_end": "Time to Thinking End",
    "total_inference_time": "Total Inference Time",
    # Action errors fed back to the model (ActionHandler / IOSActionHandler)
    "err_unknown_action_type": "Unknown action type: {action_type}",
    "err_unknown_action": "Unknown action '{action}'. Available actions: {available}",
    "err_parse_action": (
        "The previous output could not be parsed as an action ({detail}) and was not "
        "executed. Output exactly one action in the required format, e.g. "
        "do(action=\"Tap\", element=[x,y]) or finish(message=\"...\")."
    ),
    "err_invalid_args": "Invalid {action} action: {detail}",
    "err_device_failed": "{action} failed on the device: {detail}",
    "err_action_failed": "{action} failed ({error_type}): {detail}",
    "err_app_not_found": "App not found or not installed: {app}",
    "err_user_cancelled": "User cancelled sensitive operation",
    "err_blind_action_blocked": (
        "No screenshot this step, so the screen cannot be seen. {action} depends on "
        "what is on screen and was blocked, not executed. Without a screenshot only "
        "these actions are allowed: {allowed}."
    ),
    "sensitive_takeover": (
        "A sensitive page such as a payment or password page is open ({page}); the "
        "agent will not act on it for you. Please complete or cancel it manually "
        "on the phone."
    ),
    "sensitive_taken_over": (
        "A sensitive page such as a payment or password page ({page}) was just handed "
        "to the user, who completed or cancelled it manually. Judge the result from "
        "the current screen; do not place the order or start the payment again."
    ),
    "permission_takeover": (
        "A system permission dialog is open ({page}); whether to grant it is your "
        "decision, the agent will not choose for you. Please tap Allow or Deny on the phone."
    ),
    "permission_taken_over": (
        "A system permission dialog ({page}) was just handed to the user, who chose "
        "Allow or Deny. Continue the task from the current screen; if the dialog is "
        "still there, do not tap its buttons, hand it to the user again with Take_over."
    ),
    "locked_takeover": (
        "The phone screen is off or locked ({page}); the agent will not unlock it "
        "for you. Please wake the screen and unlock the phone manually."
    ),
    "locked_still": (
        "The phone is still off or locked ({page}). Please unlock it, then press Enter."
    ),
    "locked_taken_over": (
        "The phone screen was off or locked ({page}) and was handed to the user to "
        "unlock. Continue the task from the current screen; if it is still on the "
        "lock screen, do not try to enter a PIN, password or pattern, hand it to the "
        "user again with Take_over."
    ),
    "err_cmd_timeout": (
        "{tool} command timed out (no response for {timeout}s); the device may be "
        "frozen or the connection unstable. Retrying once later is fine; if it keeps "
        "timing out, the user needs to check the device."
    ),
    "err_device_offline": (
        "The device is disconnected, offline or unauthorized ({tool} reported: {detail}). "
        "This is not a problem with the action itself and retrying will not help; the "
        "user must check the USB/network connection and allow debugging on the phone."
    ),
    "err_wda_unreachable": (
        "Cannot reach WebDriverAgent ({url}, reported: {detail}); the iPhone may be disconnected or WDA is "
        "not running. This is not a problem with the action itself and retrying will "
        "not help; the user must check the connection and restart WDA."
    ),
    "err_adb_keyboard_missing": (
        "Could not switch to the ADB Keyboard input method (active IME: {active_ime}), "
        "so text cannot be typed. ADB Keyboard is most likely not installed or not "
        "enabled on the device; the user must install and enable it first: "
        "https://github.com/senzhk/ADBKeyBoard"
    ),
    "arg_missing_point": "missing required argument {key}=[x, y]",
    "arg_bad_point": "{key} must be [x, y] with two numbers, got {value}",
    "arg_point_out_of_range": "{key} must use relative coordinates in 0-1000, got {value}",
    "arg_missing_app": "missing required argument app=\"<app name>\"",
    "arg_missing_query": "missing required argument query=\"<search keywords>\"",
    "err_search_no_key": (
        "Web search is not enabled (no Zhipu API key configured), so Search is "
        "unavailable and retrying will not help. Use a browser or app on the phone "
        "to look the information up instead."
    ),
    "err_search_failed": (
        "Web search failed: {detail}. You may retry once later with different "
        "keywords, or use an app on the phone instead."
    ),
    "search_no_results": "No results. Try shorter or different keywords.",
}


def get_messages(lang: str = "cn") -> dict:
    """
    Get UI messages dictionary by language.

    Args:
        lang: Language code, 'cn' for Chinese, 'en' for English.

    Returns:
        Dictionary of UI messages.
    """
    if lang == "en":
        return MESSAGES_EN
    return MESSAGES_ZH


def get_message(key: str, lang: str = "cn") -> str:
    """
    Get a single UI message by key and language.

    Args:
        key: Message key.
        lang: Language code, 'cn' for Chinese, 'en' for English.

    Returns:
        Message string.
    """
    messages = get_messages(lang)
    return messages.get(key, key)
