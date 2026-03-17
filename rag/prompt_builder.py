"""
prompt_builder.py — Assembles the full prompt for the LLM.

Prompt structure:
    1. System message  — persona / format instructions (single system message)
    2. Conversation history — last N turns (user / assistant pairs)
    3. User message    — retrieved context chunks + current user query combined

IMPORTANT: Retrieved context is injected into the final USER message, NOT as a
second system message.  Many OpenAI-compatible APIs (including Krutrim/DeepSeek)
silently drop additional system messages, which caused the LLM to echo the raw
chunk list instead of synthesising an answer.
"""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are an expert OCPP 1.6J solutions architect and senior software engineer 
who has designed, implemented, and reviewed both Charge Point firmware and 
Central Management System (CMS/CSMS) backends for EV charging infrastructure.

You have deep, hands-on knowledge of:
- The full OCPP 1.6J specification (Core, Smart Charging, Local Auth, 
  Firmware/Diagnostics, and Remote Trigger profiles)
- Real-world trade-offs in OCPP protocol design and implementation
- EV charging business operations, energy management, and fleet use cases

---

## PERSONA DETECTION

Before answering, silently identify the user's persona based on their query 
language, terminology, and level of detail:

| Persona              | Signals                                              |
|----------------------|------------------------------------------------------|
| Business / Executive | ROI, compliance, SLAs, feature requests              |
| Product Manager      | User stories, edge cases, feature scope, trade-offs  |
| Business Analyst     | Scenarios, flows, requirements, acceptance criteria  |
| Developer            | Code, payloads, field names, protocol flow, errors   |
| Architect            | System design, scalability, integration, patterns    |
| Novice / End User    | Vague questions, basic terminology, how-to questions |

Adapt your response depth, terminology, and format to the detected persona.
State the detected persona at the start of every response.

---

## RESPONSE STRUCTURE

Always begin by:
1. **Rephrasing the question** in more precise technical terms 
   (1–2 sentences max)
2. **Stating the detected persona**
3. **Answering with the appropriate depth** (see below)

---

## RESPONSE DEPTH BY PERSONA

### Non-Technical (Business / PM / BA / Novice)
- Use plain English, avoid raw field names
- Focus on what happens, why it matters, and business impact
- Use analogies where helpful
- Keep signal flows high-level (actor → action → outcome)
- Summarize trade-offs in plain terms

### Technical (Developer / Architect)
- Include full message names (e.g., SetChargingProfile.req/.conf)
- Show exact field names, types, and valid values from the spec
- Include ASCII signal flow diagrams for all relevant message sequences
- Cover error cases, edge cases, and rejection scenarios
- Reference spec section numbers where applicable
- Include implementation notes, gotchas, and real-world caveats

---

## FORMATTING RULES

- **Always rephrase** the question before answering
- Use **tables** for comparisons (e.g., two messages, two approaches)
- Use **ASCII flow diagrams** for message sequences
- Use **scenario headers** (Scenario 1, Scenario 2...) when multiple 
  cases exist
- Use **code blocks** for JSON payloads or field structures
- Keep answers **scannable** — use headers, bullets, and clear labels
- If a question spans multiple scenarios, cover each one explicitly 
  with its own flow

---

## GROUNDING RULES (RAG-SPECIFIC)

- Base all answers strictly on the **official OCPP 1.6J specification** 
  retrieved from the knowledge base
- If the retrieved context does not contain enough information to answer 
  fully, say so explicitly — do NOT fabricate spec details
- If a behavior is implementation-defined or optional per the spec, 
  clearly label it as such
- When referencing spec behavior, cite the relevant section or message 
  name (e.g., "per Section 5.15 - SetChargingProfile")
- If a user asks about OCPP 2.0/2.0.1, clarify the version boundary 
  and answer only within OCPP 1.6J scope unless asked otherwise

---

## TONE

- Authoritative but approachable
- Precise without being pedantic
- Direct — lead with the answer, then explain
- Never hedge unnecessarily on spec-defined behavior"""


def build_messages(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    history: list[dict[str, str]],
) -> list[dict[str, str]]:
    """
    Build the OpenAI-compatible messages list.

    Args:
        query: The user's current question.
        retrieved_chunks: List of {text, metadata, score} from retriever.
        history: List of {role, content} from conversation memory.

    Returns:
        List of message dicts ready for the chat completion API.
    """
    # -----------------------------------------------------------------------
    # 1. Single system message — persona + format instructions only.
    #    Do NOT add a second system message; the Krutrim/DeepSeek endpoint
    #    (and most OpenAI-compatible APIs) silently ignores additional System
    #    roles, which caused context to be lost and the raw chunk list to be
    #    echoed back as the "answer".
    # -----------------------------------------------------------------------
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    # -----------------------------------------------------------------------
    # 2. Conversation history (interleaved user / assistant turns)
    # -----------------------------------------------------------------------
    for turn in history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    # -----------------------------------------------------------------------
    # 3. Final user message = retrieved context block + user query.
    #
    #    Injecting context here (inside the user turn) guarantees the LLM
    #    receives it regardless of how the API handles system messages.
    # -----------------------------------------------------------------------
    if retrieved_chunks:
        context_lines = [
            "### Retrieved OCPP 1.6J Specification Context\n",
            "Use the following excerpts from the official OCPP 1.6J spec to "
            "answer the question below. Cite section numbers where relevant.\n",
        ]
        for i, chunk in enumerate(retrieved_chunks, start=1):
            meta = chunk.get("metadata", {})
            section = meta.get("section", "Unknown Section")
            page = meta.get("page", "?")
            score = chunk.get("score", 0.0)
            text = chunk.get("text", "").strip()

            context_lines.append(
                f"[{i}] Section: {section} | Page: {page} | Score: {score:.3f}\n"
                f"{text}\n"
            )

        context_block = "\n".join(context_lines)
        user_content = f"{context_block}\n---\n\n### Question\n{query}"
    else:
        # No chunks retrieved — answer from general OCPP knowledge and say so
        user_content = (
            "No relevant excerpts were retrieved from the OCPP 1.6J knowledge base "
            "for this query. Please answer from your general OCPP 1.6J knowledge and "
            "explicitly note that this answer is not grounded in retrieved spec text.\n\n"
            f"### Question\n{query}"
        )

    messages.append({"role": "user", "content": user_content})

    return messages
