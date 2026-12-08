
from typing import Dict, List

from openai import OpenAI
from google import genai
from google.genai import types

from src.utils.config import (
    LLM_MODEL,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    GEMINI_API_KEY,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_context(retrieved_chunks: List[Dict]) -> str:
    """
    Combine retrieved document chunks into a context
    containing source and page information.
    """

    if not retrieved_chunks:
        return ""

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata", {})

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")

        context_parts.append(
            f"[Source {index}: {source}, Page {page}]\n"
            f"{chunk['text']}"
        )

    return "\n\n".join(context_parts)


def generate_answer(
    question: str,
    retrieved_chunks: List[Dict],
) -> Dict:
    """
    Generate an answer using retrieved document context.

    Supports OpenAI and Google Gemini.
    Answers must be grounded in the supplied context.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not retrieved_chunks:
        return {
            "answer": (
                "I could not find relevant information in the "
                "available documents to answer this question."
            ),
            "sources": [],
            "model": None,
        }

    context = build_context(retrieved_chunks)

    provider = LLM_PROVIDER.lower()

    if provider == "openai":
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "OpenAI API key is not configured. "
                "Set OPENAI_API_KEY in your .env file."
            )

    elif provider == "gemini":
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "Gemini API key is not configured. "
                "Set GEMINI_API_KEY in your .env file."
            )

    else:
        raise ValueError(
            f"Unsupported LLM provider: {LLM_PROVIDER}"
        )

    system_prompt = """
    You are a document question-answering assistant.

    Answer the user's question using ONLY the supplied context.

    Rules:
    1. Do not use outside knowledge.
    2. Do not invent facts or unsupported details.
    3. If the context does not contain the answer, clearly say so.
    4. Cite supporting information using the source filename
       and page number provided in the context.
    5. Write clear, concise, technically accurate answers.
    """

    user_prompt = f"""
    Context:
    {context}

    Question:
    {question}

    Provide an answer with source citations.
    """

    logger.info("Generating answer using model: %s", LLM_MODEL)

    if provider == "openai":

        client = OpenAI(api_key=OPENAI_API_KEY)

        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        answer = response.choices[0].message.content or ""

    else:

        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.2,
            ),
        )

        answer = response.text or ""

    sources = []

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata", {})

        source = {
            "source": metadata.get("source", "Unknown"),
            "page": metadata.get("page", "Unknown"),
        }

        if source not in sources:
            sources.append(source)

    logger.info("Answer generation completed successfully.")

    return {
        "answer": answer.strip(),
        "sources": sources,
        "model": LLM_MODEL,
    }
