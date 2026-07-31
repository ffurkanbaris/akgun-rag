"""
LLM Generation Layer (Google Gemini)
=====================================
Wraps langchain-google-genai to:
  - Build a RAG prompt with retrieved context chunks
  - Stream or invoke the Gemini model
  - Return the generated answer with source citations
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from loguru import logger

from src.config import Settings, get_settings

# ── Prompt Template ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a knowledgeable AI assistant that answers questions "
    "based strictly on the provided context documents.\n\n"
    "Rules:\n"
    "- Answer ONLY based on the given context below.\n"
    "- If the context does not contain enough information, say: "
    "'I do not have enough information in the provided documents to answer this.'\n"
    "- Keep your answer clear, concise, and factual.\n"
    "- At the end of your answer, list the sources you used."
)

USER_PROMPT = """Context:
{context}

Question: {question}

Answer:"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT),
    ]
)


class GeminiLLM:
    """
    Google Gemini LLM wrapper for RAG answer generation.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._llm: ChatGoogleGenerativeAI | None = None

    def _load_llm(self) -> ChatGoogleGenerativeAI:
        if self._llm is None:
            cfg = self._settings
            logger.info(f"Initializing Gemini model: {cfg.gemini_model}")
            self._llm = ChatGoogleGenerativeAI(
                model=cfg.gemini_model,
                google_api_key=cfg.google_api_key,
                temperature=0.1,      # Low temp for factual RAG answers
                max_output_tokens=2048,
            )
        return self._llm

    @staticmethod
    def _format_context(chunks: List[Dict[str, Any]]) -> str:
        """Format retrieved chunks into a single context string."""
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source", "unknown")
            source_name = source.replace("\\", "/").split("/")[-1]
            page = chunk.get("page", "")
            page_label = f", page {page}" if page else ""
            parts.append(
                f"[{i}] (Source: {source_name}{page_label})\n{chunk['text']}"
            )
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _extract_sources(chunks: List[Dict[str, Any]]) -> List[str]:
        """Deduplicate and return source labels."""
        seen = set()
        sources = []
        for chunk in chunks:
            src = chunk.get("source", "unknown")
            src_name = src.replace("\\", "/").split("/")[-1]
            if src_name not in seen:
                seen.add(src_name)
                sources.append(src_name)
        return sources

    def generate(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        conversation_history: List[Dict[str, str]] | None = None,
    ) -> Dict[str, Any]:
        """
        Generate an answer from the question, retrieved context, and optional
        conversation history for multi-turn chat.
        """
        if not context_chunks:
            return {
                "answer": "No relevant documents found to answer this question.",
                "sources": [],
            }

        llm = self._load_llm()
        context_text = self._format_context(context_chunks)
        sources = self._extract_sources(context_chunks)

        # Build message list: system → [history turns] → current question
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in (conversation_history or [])[-6:]:  # last 3 Q&A pairs
            if turn.get("role") == "user":
                messages.append(HumanMessage(content=turn["content"]))
            elif turn.get("role") == "assistant":
                messages.append(AIMessage(content=turn["content"]))

        user_prompt = USER_PROMPT.format(context=context_text, question=question)
        messages.append(HumanMessage(content=user_prompt))

        chain = llm | StrOutputParser()
        logger.debug(f"Generating answer with {len(context_chunks)} context chunks, {len(conversation_history or [])} history turns...")
        answer = chain.invoke(messages)

        return {"answer": answer, "sources": sources}

    def stream(
        self,
        question: str,
        context_chunks: List[Dict[str, Any]],
        conversation_history: List[Dict[str, str]] | None = None,
    ) -> Iterator[str]:
        """
        Stream the answer token by token, including optional conversation history
        for multi-turn context.
        """
        if not context_chunks:
            yield "No relevant documents found to answer this question."
            return

        llm = self._load_llm()
        context_text = self._format_context(context_chunks)

        # Build message list: system → [history turns] → current question
        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for turn in (conversation_history or [])[-6:]:  # last 3 Q&A pairs
            if turn.get("role") == "user":
                messages.append(HumanMessage(content=turn["content"]))
            elif turn.get("role") == "assistant":
                messages.append(AIMessage(content=turn["content"]))

        user_prompt = USER_PROMPT.format(context=context_text, question=question)
        messages.append(HumanMessage(content=user_prompt))

        chain = llm | StrOutputParser()
        for token in chain.stream(messages):
            yield token
