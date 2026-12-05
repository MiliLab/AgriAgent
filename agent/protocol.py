import json
from typing import Any


def swift_hermes_system_prompt(base_system: str, tools: Any) -> str:
    """Render the current ms-swift ``HermesAgentTemplate`` tools prompt.

    Keep this helper byte-compatible with
    ``swift.agent_template.hermes.HermesAgentTemplate._format_tools`` so the
    evaluator does not hand-author a near-but-different tools context.  In
    particular, Hermes serializes each tool object on its own line rather than
    placing the tool list in one JSON array.
    """
    if isinstance(tools, str):
        parsed = json.loads(tools)
    else:
        parsed = tools
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list) or not all(
        isinstance(tool, dict) for tool in parsed
    ):
        raise ValueError("tools must be a JSON list of objects")
    # BaseAgentTemplate.wrap_tool: preserve an already OpenAI-wrapped function
    # schema, otherwise add the same wrapper used by ms-swift.
    wrapped = [
        tool
        if "type" in tool and "function" in tool
        else {"type": "function", "function": tool}
        for tool in parsed
    ]
    tool_descs = [json.dumps(tool, ensure_ascii=False) for tool in wrapped]
    return (
        f"{base_system or ''}\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        + "\n".join(tool_descs)
        + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )


def repair_instruction(errors):
    details = "; ".join(map(str, errors))
    if any(
        key in details
        for key in (
            "malformed_final",
            "placeholder_analysis",
            "duplicate_or_nested_final_tags",
            "nested_final_tags",
        )
    ):
        action = (
            "Keep your existing observations, candidate comparisons, evidence, exclusions and uncertainty. "
            "Move the complete substantive analysis inside a single <think> opening tag and </think> closing tag. "
            "Then put your existing answer inside a single <answer>...</answer> block. "
            "Do not discard the analysis or output the literal placeholder word analysis. "
            "Do not write Analysis: or any prose outside the tags. This is a formatting correction only; do not change your diagnosis."
        )
    elif "invalid_rag_arguments" in details:
        action = (
            "Call agrinet_rag_search with retrieval_type visual/name/semantic, a nonempty query and rationale, and top_k=3. "
            "Visual automatically uses the bound query image; image may be omitted or equal query_image. "
            "Name and semantic must omit image. Do not add any other arguments."
        )
    else:
        action = "Follow the public tool schema and required classifier-before-RAG order; complete required tools before a final answer."
    return (
        "Protocol repair only: "
        + details
        + ". "
        + action
        + " No answer correction is supplied."
    )
