from dataclasses import dataclass

from langchain_core.messages import HumanMessage


@dataclass(frozen=True)
class AgentReply:
    answer: str
    tools: list[str]


def ask(graph, question: str, thread_id: str, recursion_limit: int = 12) -> AgentReply:
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    result = graph.invoke({"messages": [HumanMessage(question)]}, config=config)
    messages = result["messages"]

    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    tools = [
        call["name"]
        for message in messages[last_human + 1 :]
        for call in (getattr(message, "tool_calls", None) or [])
    ]
    return AgentReply(answer=str(messages[-1].content), tools=tools)