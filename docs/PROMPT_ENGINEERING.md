# Prompt Engineering

All prompts are defined inside each agent class — `system_prompt` as a
class attribute, `_get_user_message()` for the per-call user turn.
Keeping prompts co-located with their agent makes iteration straightforward
and the "demonstrate prompt engineering" deliverable easy to point to.

---

## System prompts

Each agent has a distinct system prompt that establishes a domain persona
and expected behaviour. Example — StoryDrafterAgent:

```
You are an experienced Agile Business Analyst and Product Owner assistant.
You turn requirements into clear, well-structured backlog items. You are
precise, never invent requirements not grounded in the source text, and
always follow the requested output format exactly.
```

The "never invent requirements not grounded in the source text" line is the
single most important anti-hallucination instruction. Without it, Claude
would regularly infer scope (rollout percentages, A/B test plans, specific
SLAs) that was never mentioned. With it, stories stay tightly grounded.

---

## Tool schemas

Tool-calling agents (DocumentAgent, ChunkerAgent, ContextAgent,
ReviewerAgent) define their tools as Anthropic JSON schema dicts on the
class. Claude reads these schemas and decides which tools to call — the
agent does not hardcode the order.

Example — ContextAgent tool definition:

```python
{
    "name": "search_backlog_for",
    "description": (
        "Search the pre-built backlog index for the most similar existing "
        "items to a given requirement chunk. Returns ranked results with "
        "similarity scores."
    ),
    "input_schema": {
        "type": "object",
        "required": ["chunk_id", "requirement_text"],
        "properties": {
            "chunk_id":         {"type": "string"},
            "requirement_text": {"type": "string"},
            "top_k":            {"type": "integer", "default": 3},
        },
    },
}
```

The description is effectively part of the prompt — clear, specific
descriptions produce more reliable tool invocation than vague ones.

---

## StoryDrafterAgent — the main generation prompt

This is the most complex prompt in the pipeline. It has five parts:

**1. Task framing + count anchor**
```
For EACH of the {n} requirement(s) below, draft one backlog user story.
```
Stating the exact count upfront reduces off-by-one errors in the response.

**2. Explicit rules (negative instructions included)**
```
Rules:
- Base each story ONLY on the text of its requirement.
  Do not invent scope that isn't implied by the text.
- If related existing backlog items are listed, flag overlap in "rationale".
- "priority" must be exactly one of: High, Medium, Low.
- "category": Frontend | Backend | DevOps | Security | Performance | Data | General.
- "acceptance_criteria": 2-4 concrete, testable bullets.
- Return EXACTLY {n} objects as a JSON array. No markdown fences.
```

**3. Strict JSON schema**
Every field name is specified. This eliminates the key-name drift (`"name"`
vs `"title"`, `"steps"` vs `"acceptance_criteria"`) that occurred in
earlier prompt versions without a schema.

**4. One worked few-shot example**
A single complete example anchors the expected level of detail and tone.
It is explicitly marked "for formatting reference only — do not reuse this
content" so Claude does not echo it for unrelated requirements.

**5. RAG context block per requirement**
```
REQUIREMENT 1 (id=notes.txt-1):
"Customers want Apple Pay support during checkout..."
Related existing backlog items:
  [BL-101] "Add Stripe payment integration" (status=done, priority=High,
    tags=['payments','backend'], similarity=0.72)
  [BL-104] "Add PayPal as a payment option" (status=backlog, ...)
```

Retrieved items are formatted as readable context, not raw JSON.
The instruction "flag overlap in rationale" means the model surfaces
potential duplicates rather than silently copying existing scope.

---

## SummaryAgent — completion prompt

Simpler: the tally tool outputs (priority counts, category breakdown,
top themes) are pre-computed by tools before the Claude call, so the
model receives structured facts and writes prose around them.

```
Write a 4-7 bullet executive summary of key requirements in '{source_name}'.
Story breakdown: {High} High, {Medium} Medium, {Low} Low.
Areas: {category_breakdown}. Themes: {top_themes}.

Source (for reference):
{full_text[:2500]}

Return bullet points only, no preamble.
```

The "no preamble" instruction removes the default "Here is a summary…"
opener. The 2500-character text cap prevents the prompt from consuming
the full context window on long documents.

---

## Iteration history

**v1 — one call per chunk**
Each chunk sent as its own API call. Worked but produced 6-16 round trips
per document. Prompt overhead (system prompt, schema, example) dominated
token cost at short chunk lengths.

**v2 — batched, no strict schema**
Switched to one call covering all chunks. Model used inconsistent key names
(`"name"` vs `"title"`, `"steps"` vs `"acceptance_criteria"`), breaking
deterministic JSON parsing.

**v3 — batched + strict schema + few-shot + RAG context (current)**
Adding the worked example and pinning key names eliminated schema drift.
The remaining occasional failure (model wrapping the array in markdown
fences despite explicit instruction) is handled defensively in
`ai_client.extract_json()` — strip fences, then regex-locate the array —
rather than attempting a prompt that's 100% compliant 100% of the time.

**On hallucination**
The most common failure mode in v1 and v2: Claude would infer scope not
present in the source ("implement as an A/B test", "add monitoring
dashboards for this feature"). Fixed by: "Do not invent scope that isn't
implied by the text" as an explicit rule, repeated in both system prompt
and user turn. Subtle hedges ("try to stay close to") were not followed
reliably; a direct negative instruction works better.

---
