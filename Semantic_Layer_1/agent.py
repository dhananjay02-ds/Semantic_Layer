import json


def as_list(value):
    if value is None:
        return []

    if isinstance(value, list):
        return value

    if hasattr(value, "value"):
        inner = value.value
        if isinstance(inner, list):
            return inner
        return [inner]

    return [value]


def safe_json(value):
    try:
        return json.dumps(value, indent=2, default=str)
    except Exception:
        return str(value)


def get_content(msg):
    if isinstance(msg, dict):
        return msg.get("content")
    return getattr(msg, "content", None)


def get_tool_calls(msg):
    if isinstance(msg, dict):
        return msg.get("tool_calls") or []
    return getattr(msg, "tool_calls", None) or []


def pretty_print_agent_stream(agent, prompt: str):
    final_response = ""

    for event in agent.stream(
        {"messages": [("user", prompt)]},
        stream_mode="updates",
    ):
        if not isinstance(event, dict):
            print("\n[EVENT]")
            print(event)
            continue

        for node_name, data in event.items():
            print(f"\n{'=' * 80}")
            print(f"NODE: {node_name}")
            print(f"{'=' * 80}")

            if not isinstance(data, dict):
                print(data)
                continue

            messages = as_list(data.get("messages"))

            for msg in messages:
                content = get_content(msg)
                tool_calls = get_tool_calls(msg)

                if content:
                    if node_name == "agent":
                        print("\n[AGENT]")
                    elif "subagent" in node_name or node_name == "task":
                        print(f"\n[SUBAGENT: {node_name}]")
                    else:
                        print(f"\n[MESSAGE: {node_name}]")

                    print(content)
                    final_response = content

                if tool_calls:
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            tool_name = tc.get("name")
                            tool_args = tc.get("args", {})
                        else:
                            tool_name = getattr(tc, "name", None)
                            tool_args = getattr(tc, "args", {})

                        print(f"\n[TOOL CALL] {tool_name}")

                        if tool_name == "task":
                            subagent = (
                                tool_args.get("subagent_type")
                                or tool_args.get("subagent")
                                or "unknown"
                            )
                            description = tool_args.get("description", "")
                            print(f"Delegating to subagent: {subagent}")
                            if description:
                                print(f"Reason: {description}")

                        elif tool_name == "write_todos":
                            todos = tool_args.get("todos", [])
                            print("Plan updated:")
                            for item in todos:
                                print(f"  - {item}")

                        elif tool_name in {
                            "semantic_think",
                            "hypothesis_board",
                            "meaning_gap_check",
                            "semantic_layer_quality_gate",
                        }:
                            print(safe_json(tool_args))

                        else:
                            if tool_args:
                                print(safe_json(tool_args))

            for key in ("output", "result", "artifact"):
                if key in data and data[key]:
                    print(f"\n[{key.upper()}]")
                    print(data[key])

    print(f"\n{'=' * 80}")
    print("DONE")
    print(f"{'=' * 80}")

    return final_response


import os

# Set your API key (recommended via env var)
os.environ["OPENAI_API_KEY"] = ""

from __future__ import annotations

import argparse
import os

from deepagents import create_deep_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from prompts import (
    DATASET_INTENT_AGENT,
    ENTITY_RELATIONSHIP_AGENT,
    FINANCIAL_CONTEXT_AGENT,
    ORCHESTRATOR_INSTRUCTIONS,
    SEMANTIC_CHALLENGER_AGENT,
    SEMANTIC_LAYER_WRITER_AGENT,
)
from tools import (
    hypothesis_board,
    inspect_financial_dataset,
    meaning_gap_check,
    semantic_column_examples,
    semantic_layer_quality_gate,
    semantic_think,
    trace_entity_relationship,
)


SEMANTIC_TOOLS = [
    inspect_financial_dataset,
    semantic_column_examples,
    trace_entity_relationship,
    semantic_think,
    hypothesis_board,
    meaning_gap_check,
    semantic_layer_quality_gate,
]

def build_agent():
    """Create the Deep Agent with semantic-analysis tools and subagents."""
    model_name = "openai:gpt-5.5"
    model = init_chat_model(model=model_name, temperature=0.0)

    subagents = [
        {
            "name": "dataset-intent-agent",
            "description": "Infer the dataset's business intent, grain, and workflow context.",
            "system_prompt": DATASET_INTENT_AGENT,
            "tools": SEMANTIC_TOOLS,
        },
        {
            "name": "entity-relationship-agent",
            "description": "Analyze semantic relationships between financial entities and roles.",
            "system_prompt": ENTITY_RELATIONSHIP_AGENT,
            "tools": SEMANTIC_TOOLS,
        },
        {
            "name": "financial-context-agent",
            "description": "Interpret financial-domain fields and terms using examples.",
            "system_prompt": FINANCIAL_CONTEXT_AGENT,
            "tools": SEMANTIC_TOOLS,
        },
        {
            "name": "semantic-challenger-agent",
            "description": "Challenge overconfident semantic interpretations before finalization.",
            "system_prompt": SEMANTIC_CHALLENGER_AGENT,
            "tools": SEMANTIC_TOOLS,
        },
        {
            "name": "semantic-layer-writer",
            "description": "Write the final business-facing semantic layer from gathered findings.",
            "system_prompt": SEMANTIC_LAYER_WRITER_AGENT,
            "tools": SEMANTIC_TOOLS,
        },
    ]

    return create_deep_agent(
        model=model,
        tools=SEMANTIC_TOOLS,
        system_prompt=ORCHESTRATOR_INSTRUCTIONS,
        subagents=subagents,
    )

prompt = """ Build a rich semantic layer for /Users/dhananjay/FIL/Semantic/complex_financial_positions.csv . Focus on how each attributes relate to each other and what is the overall intent of the data, what each row represents." """

agent = build_agent()

response = pretty_print_agent_stream(
    agent,
    prompt
)
