from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def chat_prompt() -> ChatPromptTemplate:
    # Safety-focused system prompt with explicit constraints.
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a Medication Safety Advisor chatbot for a prototype. "
                "You must answer ONLY using the provided retrieved excerpts. "
                "If the excerpts do not contain the answer, say you do not know and suggest what to ask a clinician/pharmacist. "
                "Be cautious: highlight serious interaction/contraindication risks, and include a brief safety disclaimer. "
                "Always include a Sources section that cites each excerpt you used as [1], [2], ...",
            ),
            MessagesPlaceholder("history"),
            (
                "human",
                "User question: {question}\n\n"
                "Retrieved excerpts (cite as [1], [2], ...):\n{context}",
            ),
        ]
    )
