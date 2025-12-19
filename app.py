from __future__ import annotations

import os
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage

from medsafe.config import DEFAULT_PATHS
from medsafe.prompting import chat_prompt
from medsafe.rag import VectorStoreConfig, llm_backend, load_vectorstore


def format_context(docs: list[Any]) -> tuple[str, list[dict[str, Any]]]:
    """Return a numbered context string + a parallel list of citation metadata."""
    blocks: list[str] = []
    cites: list[dict[str, Any]] = []

    for i, d in enumerate(docs, start=1):
        meta = dict(d.metadata or {})
        excerpt = (d.page_content or "").strip()
        blocks.append(f"[{i}] Drug: {meta.get('drug')} | Section: {meta.get('section')}\n{excerpt}")

        cites.append(
            {
                "idx": i,
                "drug": meta.get("drug"),
                "section": meta.get("section"),
                "set_id": meta.get("set_id"),
                "effective_time": meta.get("effective_time"),
                "source": meta.get("source"),
            }
        )

    return "\n\n".join(blocks), cites


def get_history_messages(max_turns: int = 6):
    msgs = st.session_state.get("messages", [])
    # Keep last N messages for follow-up handling.
    return msgs[-max_turns:]


st.set_page_config(page_title="Medication Safety Advisor (Prototype)")

load_dotenv()

st.title("Medication Safety Advisor (Prototype)")
st.caption("Retrieval-Augmented Generation (RAG) over FDA label excerpts. Not medical advice.")

with st.sidebar:
    st.subheader("Setup")
    st.write("1) Download labels → 2) Build vector DB → 3) Ask questions")
    st.code(
        """/workspace/.venv/bin/python scripts/download_openfda_labels.py --drugs metformin ibuprofen warfarin acetaminophen amoxicillin
/workspace/.venv/bin/python scripts/build_vectorstore.py --reset
/workspace/.venv/bin/streamlit run app.py""",
        language="bash",
    )

    st.subheader("LLM")
    backend = llm_backend()
    if backend == "openai":
        st.success("LLM backend: OpenAI (OPENAI_API_KEY detected)")
    elif backend == "ollama":
        st.info("LLM backend: Ollama (set OLLAMA_MODEL)")
    else:
        st.warning("No LLM configured. The app will show retrieved excerpts + a draft answer template.")
        st.write("To enable OpenAI: set environment variable OPENAI_API_KEY.")


cfg = VectorStoreConfig(persist_directory=DEFAULT_PATHS.chroma_dir)

try:
    vectorstore = load_vectorstore(cfg)
except Exception as e:
    st.error("Vector DB not found yet. Run scripts/build_vectorstore.py first.")
    st.exception(e)
    st.stop()

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    role = "assistant" if isinstance(m, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(m.content)

question = st.chat_input("Ask about interactions, contraindications, side effects, or dosing...")
if question:
    user_msg = HumanMessage(content=question)
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(question)

    # Retrieve
    # LangChain retrievers are Runnables in recent versions.
    docs = retriever.invoke(question)
    context, citations = format_context(docs)

    # Generate
    backend = llm_backend()
    if backend == "openai":
        from langchain_openai import ChatOpenAI

        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        llm = ChatOpenAI(model=model, temperature=0.2)

        prompt = chat_prompt()
        chain = prompt | llm

        history = get_history_messages(max_turns=8)
        resp = chain.invoke({"question": question, "context": context, "history": history})
        answer_text = resp.content
    elif backend == "ollama":
        from langchain_community.chat_models import ChatOllama

        model = os.getenv("OLLAMA_MODEL", "mistral")
        llm = ChatOllama(model=model, temperature=0.2)

        prompt = chat_prompt()
        chain = prompt | llm

        history = get_history_messages(max_turns=8)
        resp = chain.invoke({"question": question, "context": context, "history": history})
        answer_text = resp.content
    else:
        answer_text = (
            "I can’t run an LLM yet (no OPENAI_API_KEY / OLLAMA_MODEL configured).\n\n"
            "Here are the most relevant FDA label excerpts I retrieved. If you enable an LLM, I will generate a concise answer from these sources.\n\n"
            "**Retrieved excerpts**\n\n"
            f"{context}\n\n"
            "**Draft answer template (fill using excerpts above)**\n"
            "- Key point(s): ...\n"
            "- Safety note: ...\n"
            "- When to seek medical help: ...\n"
        )

    # Always attach a concise sources list (so citations are present even if the LLM forgets).
    source_lines: list[str] = []
    for c in citations:
        source_lines.append(
            f"[{c['idx']}] {c.get('drug')} — {c.get('section')} (set_id: {c.get('set_id')}, effective: {c.get('effective_time')})"
        )
    if source_lines:
        answer_text = answer_text.rstrip() + "\n\n**Sources (retrieved excerpts)**\n" + "\n".join(f"- {s}" for s in source_lines)

    # Append assistant message
    st.session_state.messages.append(AIMessage(content=answer_text))

    with st.chat_message("assistant"):
        st.markdown(answer_text)

        with st.expander("Sources used (metadata)"):
            st.json(citations)
