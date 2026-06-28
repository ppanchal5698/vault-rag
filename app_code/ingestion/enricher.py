"""
LLM Metadata Enricher — Hypothetical Questions & Summaries
===========================================================
Passes each chunk through qwen2.5:7b (via Ollama) to generate:
  1. Three hypothetical questions this chunk answers.
  2. A one-sentence conceptual summary (abstract).
  3. Document type, organizations, and people mentioned.

This solves the "vocabulary mismatch" problem:
  User query: "What happens if a contract expires?" 
  Chunk text: "Upon termination of agreement term, parties must..."
  => Generated question covers both phrasings => better retrieval recall.

Source: HyDE (Hypothetical Document Embeddings) technique, adapted for metadata:
  Gao et al., 2022 — "Precise Zero-Shot Dense Retrieval without Relevance Labels"
  https://arxiv.org/abs/2212.10496

We use Ollama's local HTTP API (not LangChain) for direct, dependency-light calls.
Ref: https://github.com/ollama/ollama/blob/main/docs/api.md
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from common.config import get_settings
from ingestion.chunker import RawChunk

logger = logging.getLogger(__name__)
settings = get_settings()

METADATA_PROMPT_TEMPLATE = """You are a knowledge extraction assistant. Analyze the following text chunk and produce:

1. THREE hypothetical questions that this chunk directly answers (different phrasings, varying vocabulary)
2. ONE concise one-sentence summary of what this chunk contains
3. document_type: classify the document fragment (e.g. offer_letter, contract, invoice, policy, email, report, other). Use snake_case.
4. organizations: list of company or organization names mentioned (empty list if none)
5. people: list of person names mentioned (empty list if none)

Respond ONLY with valid JSON in this exact format, no other text:
{{
  "questions": ["question1", "question2", "question3"],
  "summary": "one sentence summary here",
  "document_type": "offer_letter",
  "organizations": ["Company Name LLC"],
  "people": ["Jane Doe"]
}}

TEXT CHUNK:
{text}
"""


@dataclass
class EnrichmentResult:
    questions: list[str]
    summary: str
    document_type: str
    organizations: list[str]
    people: list[str]
    status: str  # "ok" | "failed"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
async def _call_ollama(
    prompt: str,
    model: str,
    client: httpx.AsyncClient,
    temperature: float = 0.1,
) -> str:
    """
    Make a non-streaming chat completion call to local Ollama.
    Ref: https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-chat-completion
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": 768,
        },
    }
    response = await client.post(
        f"{settings.ollama_base_url}/api/chat",
        json=payload,
        timeout=120.0,
    )
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"]


def _parse_metadata_response(raw: str) -> EnrichmentResult:
    """
    Parse LLM JSON response into structured enrichment fields.
    Falls back gracefully if the model does not produce valid JSON.
    """
    if not raw or not raw.strip():
        logger.warning(
            "Empty metadata response from model %s (check think mode / num_predict)",
            settings.llm_metadata_model,
        )
        return EnrichmentResult(
            questions=[],
            summary="",
            document_type="",
            organizations=[],
            people=[],
            status="failed",
        )

    text = raw.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if lines[-1].startswith("```") else "\n".join(lines[1:])

    try:
        data = json.loads(text)
        questions = data.get("questions", [])
        summary = data.get("summary", "")
        document_type = data.get("document_type", "") or ""
        organizations = data.get("organizations", []) or []
        people = data.get("people", []) or []

        if isinstance(questions, list) and len(questions) >= 1 and summary:
            return EnrichmentResult(
                questions=questions[:3],
                summary=summary,
                document_type=str(document_type),
                organizations=[str(o) for o in organizations if o],
                people=[str(p) for p in people if p],
                status="ok",
            )
    except (json.JSONDecodeError, KeyError, TypeError):
        logger.warning("Failed to parse metadata JSON: %s", raw[:200])

    return EnrichmentResult(
        questions=[],
        summary="",
        document_type="",
        organizations=[],
        people=[],
        status="failed",
    )


async def enrich_chunk(
    chunk: RawChunk,
    client: httpx.AsyncClient,
    model: Optional[str] = None,
) -> EnrichmentResult:
    """
    Enrich a single chunk with hypothetical questions, summary, and entities.

    Args:
        chunk: Raw text chunk.
        client: Shared async HTTP client.
        model: Ollama model name (defaults to settings.llm_metadata_model).

    Returns:
        EnrichmentResult with questions, summary, entities, and status.
    """
    if model is None:
        model = settings.llm_metadata_model

    prompt = METADATA_PROMPT_TEMPLATE.format(text=chunk.text[:3000])

    try:
        raw_response = await _call_ollama(prompt, model, client)
        return _parse_metadata_response(raw_response)
    except Exception as exc:
        logger.error("Metadata enrichment failed for chunk %d: %s", chunk.chunk_index, exc)
        return EnrichmentResult(
            questions=[],
            summary="",
            document_type="",
            organizations=[],
            people=[],
            status="failed",
        )
