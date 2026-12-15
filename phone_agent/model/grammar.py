"""XGrammar EBNF grammar enforcing the <think>/<answer> output format.

Mirrors the action set defined in phone_agent/config/prompts_zh.py and
prompts_en.py. Sent to vLLM as a grammar constraint (structured_outputs.grammar
on newer vLLM, guided_grammar on older vLLM; see ModelClient._build_extra_body)
so the model cannot drift away from the format the system prompt asks for.
"""

# Matches what AutoGLM-Phone-9B actually generates: it starts directly with the
# thinking text (no leading <think>) and stops with EOS right after the action
# (no trailing </answer>), e.g. "...思考...</think>\n<answer>do(action=...)".
# <think>/</think>/<answer>/</answer> are single special tokens; requiring the
# leading <think> or trailing </answer> forces tokens the model never produces,
# and vLLM 0.31 answered every such request with HTTP 500. Both are optional.
# Strings exclude '<' so the special tokens can't leak into an argument (seen
# as finish(message="...</think>\n<answer>finish(message=") without it).
#
# Strings may contain plain double quotes, e.g. finish(message="已搜索"德赛西威"").
# A string is always the last argument of its action, so only quotes followed
# by ")" close it (string_end includes that ")"). Excluding '"' altogether cut
# messages off at the first quote: the model wrote 搜索了" meaning to open a
# quote, and the grammar forced ")" right after it. parse_action reads such
# actions back (ast can't, as the quotes aren't escaped).
ACTION_GRAMMAR = r"""
root ::= "<think>"? think "</think>" "\n"? "<answer>" action "</answer>"?

think ::= [^<]*

action ::= do_launch | do_tap | do_tap_msg | do_type | do_type_name
         | do_interact | do_swipe | do_note | do_call_api
         | do_long_press | do_double_tap | do_take_over
         | do_back | do_home | do_wait | do_search | finish

string_end ::= "\"" string_char* "\""+ ")"
string_char ::= [^"\\<] | "\""+ [^")\\<]
int ::= [0-9]+
point ::= "[" int "," int "]"

do_launch ::= "do(action=\"Launch\", app=" string_end
do_tap ::= "do(action=\"Tap\", element=" point ")"
do_tap_msg ::= "do(action=\"Tap\", element=" point ", message=" string_end
do_type ::= "do(action=\"Type\", text=" string_end
do_type_name ::= "do(action=\"Type_Name\", text=" string_end
do_interact ::= "do(action=\"Interact\")"
do_swipe ::= "do(action=\"Swipe\", start=" point ", end=" point ")"
do_note ::= "do(action=\"Note\", message=" string_end
do_call_api ::= "do(action=\"Call_API\", instruction=" string_end
do_long_press ::= "do(action=\"Long Press\", element=" point ")"
do_double_tap ::= "do(action=\"Double Tap\", element=" point ")"
do_take_over ::= "do(action=\"Take_over\", message=" string_end
do_back ::= "do(action=\"Back\")"
do_home ::= "do(action=\"Home\")"
do_wait ::= "do(action=\"Wait\", duration=" string_end
do_search ::= "do(action=\"Search\", query=" string_end
finish ::= "finish(message=" string_end
"""
