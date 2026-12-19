from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from rag_assistant.agent.prompts import SYSTEM_PROMPT

TOOL_ERROR_MARKERS = ("tool_use_failed", "Tool call validation failed")
MAX_MODEL_ATTEMPTS = 2

# max calls per question for tools that are slow or expensive
TOOL_LIMITS = {"current_events_search": 2}

RETRY_HINT = (
    "Your previous tool call was malformed. Either call the tool again with "
    "every required argument, or answer without using tools."
)
LIMIT_HINT = (
    "You have reached the limit for a tool in this question. "
    "Answer now using the results you already have."
)
FALLBACK_ANSWER = (
    "I had trouble using my tools for that request. "
    "Could you rephrase the question or try a simpler version of it?"
)


def is_tool_call_error(exc: Exception) -> bool:
    return any(marker in str(exc) for marker in TOOL_ERROR_MARKERS)


def exhausted_tools(messages: list) -> set[str]:
    """Names of limited tools already called the maximum number of times this turn."""
    last_human = max(
        (i for i, m in enumerate(messages) if m.type == "human"), default=-1
    )
    counts: dict[str, int] = {}
    for message in messages[last_human + 1 :]:
        for call in getattr(message, "tool_calls", None) or []:
            counts[call["name"]] = counts.get(call["name"], 0) + 1
    return {name for name, limit in TOOL_LIMITS.items() if counts.get(name, 0) >= limit}


def build_graph(llm, tools: list, checkpointer=None):
    full_model = llm.bind_tools(tools)

    def agent(state: MessagesState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        model = full_model

        exhausted = exhausted_tools(state["messages"])
        if exhausted:
            allowed = [t for t in tools if t.name not in exhausted]
            model = llm.bind_tools(allowed)
            messages = messages + [SystemMessage(content=LIMIT_HINT)]

        for attempt in range(MAX_MODEL_ATTEMPTS):
            try:
                return {"messages": [model.invoke(messages)]}
            except Exception as exc:
                if not is_tool_call_error(exc):
                    raise
                if attempt == 0:
                    messages = messages + [SystemMessage(content=RETRY_HINT)]
        return {"messages": [AIMessage(content=FALLBACK_ANSWER)]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)