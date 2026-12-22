import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage

DOC_TOOL = "search_documents"
_SOURCE_MARKER = re.compile(r"\[\d+\] \(source: ([^)\n]+)\)\n")


@dataclass(frozen=True)
class Source:
    file: str
    text: str


@dataclass(frozen=True)
class AgentReply:
    answer: str
    tools: list[str]
    sources: list[Source] = field(default_factory=list)


def parse_sources(content: str) -> list[Source]:
    """Turn the search_documents tool output back into (file, passage) pairs."""
    matches = list(_SOURCE_MARKER.finditer(content))
    sources = []
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        sources.append(Source(file=match.group(1), text=content[match.end() : end].strip()))
    return sources


def ask(graph, question: str, thread_id: str, recursion_limit: int = 12) -> AgentReply:
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }
    result = graph.invoke({"messages": [HumanMessage(question)]}, config=config)
    messages = result["messages"]

    last_human = max(i for i, m in enumerate(messages) if m.type == "human")
    this_turn = messages[last_human + 1 :]

    tools = [
        call["name"]
        for message in this_turn
        for call in (getattr(message, "tool_calls", None) or [])
    ]
    sources: list[Source] = []
    for message in this_turn:
        if message.type == "tool" and getattr(message, "name", None) == DOC_TOOL:
            sources.extend(parse_sources(str(message.content)))

    return AgentReply(answer=str(messages[-1].content), tools=tools, sources=sources)