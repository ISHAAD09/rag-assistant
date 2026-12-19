from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from rag_assistant.agent.prompts import SYSTEM_PROMPT

TOOL_ERROR_MARKERS = ("tool_use_failed", "Tool call validation failed")
MAX_MODEL_ATTEMPTS = 2

RETRY_HINT = (
    "Your previous tool call was malformed. Either call the tool again with "
    "every required argument, or answer without using tools."
)
FALLBACK_ANSWER = (
    "I had trouble using my tools for that request. "
    "Could you rephrase the question or try a simpler version of it?"
)


def is_tool_call_error(exc: Exception) -> bool:
    return any(marker in str(exc) for marker in TOOL_ERROR_MARKERS)


def build_graph(llm, tools: list, checkpointer=None):
    model = llm.bind_tools(tools)

    def agent(state: MessagesState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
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