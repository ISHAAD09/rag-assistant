import uuid

import streamlit as st

from rag_assistant.agent.factory import build_agent
from rag_assistant.agent.runner import ask
from rag_assistant.config import get_settings
from rag_assistant.observability import enable_tracing

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="🔎")


@st.cache_resource(show_spinner="Loading models (first run takes a minute)...")
def load_agent():
    settings = get_settings()
    enable_tracing(settings)
    return build_agent(settings)


def show(text: str) -> str:
    # Streamlit treats $...$ as math, which garbles prices like $346.11
    return text.replace("$", "\\$")


def new_conversation() -> None:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []


def render_extras(tools: list[str], sources: list[dict]) -> None:
    if tools:
        st.caption("Tools used: " + ", ".join(tools))
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for number, source in enumerate(sources, start=1):
                st.markdown(f"**[{number}] {source['file']}**")
                st.markdown(show(source["text"]))


agent = load_agent()

if "thread_id" not in st.session_state:
    new_conversation()

with st.sidebar:
    st.header("Multi-Source Agentic RAG")
    st.caption(f"Conversation {st.session_state.thread_id[:8]}")
    if st.button("New conversation"):
        new_conversation()
        st.rerun()
    st.markdown(
        "**Sources**\n"
        "- Your documents (hybrid RAG)\n"
        "- Wikipedia\n"
        "- Web search\n"
        "- Stock prices\n"
        "- Calculator"
    )

st.title("Agentic RAG Assistant")

for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(show(item["content"]))
        render_extras(item.get("tools", []), item.get("sources", []))

question = st.chat_input("Ask about RAG, LLMs, stocks, math, or anything else")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(show(question))

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = ask(agent, question, st.session_state.thread_id)
                content, tools = reply.answer, reply.tools
                sources = [{"file": s.file, "text": s.text} for s in reply.sources]
            except Exception as exc:
                content, tools, sources = f"Something went wrong: {str(exc)[:300]}", [], []
        st.markdown(show(content))
        render_extras(tools, sources)

    st.session_state.history.append(
        {"role": "assistant", "content": content, "tools": tools, "sources": sources}
    )