"""XGrammar EBNF grammar enforcing the <think>/<answer> output format.

Mirrors the action set defined in phone_agent/config/prompts_zh.py and
prompts_en.py. Used with vLLM's guided decoding (guided_grammar +
guided_decoding_backend="xgrammar") so the model cannot drift away from the
format the system prompt asks for.
"""

ACTION_GRAMMAR = r"""
root ::= "<think>" think "</think>" "\n" "<answer>" action "</answer>"

think ::= [^<]*

action ::= do_launch | do_tap | do_tap_msg | do_type | do_type_name
         | do_interact | do_swipe | do_note | do_call_api
         | do_long_press | do_double_tap | do_take_over
         | do_back | do_home | do_wait | finish

string ::= "\"" [^"\\]* "\""
int ::= [0-9]+
point ::= "[" int "," int "]"

do_launch ::= "do(action=\"Launch\", app=" string ")"
do_tap ::= "do(action=\"Tap\", element=" point ")"
do_tap_msg ::= "do(action=\"Tap\", element=" point ", message=" string ")"
do_type ::= "do(action=\"Type\", text=" string ")"
do_type_name ::= "do(action=\"Type_Name\", text=" string ")"
do_interact ::= "do(action=\"Interact\")"
do_swipe ::= "do(action=\"Swipe\", start=" point ", end=" point ")"
do_note ::= "do(action=\"Note\", message=" string ")"
do_call_api ::= "do(action=\"Call_API\", instruction=" string ")"
do_long_press ::= "do(action=\"Long Press\", element=" point ")"
do_double_tap ::= "do(action=\"Double Tap\", element=" point ")"
do_take_over ::= "do(action=\"Take_over\", message=" string ")"
do_back ::= "do(action=\"Back\")"
do_home ::= "do(action=\"Home\")"
do_wait ::= "do(action=\"Wait\", duration=" string ")"
finish ::= "finish(message=" string ")"
"""
