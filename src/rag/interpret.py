"""RAG-grounded LLM interpretation of model predictions.

Pipeline:
  1. Turn the 14 model probabilities into a prediction table (flagged vs not).
  2. Retrieve relevant knowledge-base snippets for the flagged/top findings,
     always including the limitations + disclaimer notes.
  3. Ask Claude to write a structured, citation-backed, uncertainty-aware summary
     that may ONLY use the retrieved snippets, and must include a non-diagnostic
     disclaimer (enforced by the system prompt + a strict JSON output schema).

If no ANTHROPIC_API_KEY is set and ``llm.offline_fallback`` is true, a deterministic
templated summary is produced from the snippets instead — so the whole pipeline runs
end-to-end without any API key.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np

from ..constants import LABELS
from ..utils import get_logger
from .retrieve import Retriever

logger = get_logger()

DISCLAIMER = (
    "This is an automated, assistive analysis for research and triage-support only. "
    "It is NOT a medical diagnosis and may be incorrect. All findings must be reviewed "
    "and confirmed by a qualified radiologist or physician."
)

LIMITATIONS_SOURCE = "01_limitations_and_disclaimer"

# JSON schema the LLM must fill — guarantees a grounded, parseable structure.
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_impression": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "probability": {"type": "number"},
                    "model_confidence": {"type": "string"},
                    "assessment": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["label", "probability", "model_confidence", "assessment", "citations"],
                "additionalProperties": False,
            },
        },
        "caveats": {"type": "array", "items": {"type": "string"}},
        "disclaimer": {"type": "string"},
    },
    "required": ["overall_impression", "findings", "caveats", "disclaimer"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a careful assistant that writes a cautious, structured interpretation of an AI "
    "model's chest X-ray predictions for a CLINICIAN to review. You are NOT a diagnostic device.\n\n"
    "Hard rules:\n"
    "1. Ground every clinical statement ONLY in the provided KNOWLEDGE SNIPPETS. Do not introduce "
    "facts that are not in the snippets.\n"
    "2. Cite snippets by their id in square brackets, e.g. [cardiomegaly#1]. Every item in a "
    "finding's `citations` must be an id that actually appears in the provided snippets.\n"
    "3. Use uncertainty-aware language tied to the probability and the decision threshold. NEVER "
    "state a definitive diagnosis. Prefer phrasing like 'the model suggests', 'a pattern that may "
    "be associated with', and explicit low/moderate/high model confidence.\n"
    "4. If a flagged finding has no relevant snippet, say its basis is limited rather than inventing "
    "detail.\n"
    "5. Always include the non-diagnostic disclaimer in the `disclaimer` field.\n"
    "6. Be concise and clinical."
)


# --------------------------------------------------------------------------- #
# Prediction helpers                                                          #
# --------------------------------------------------------------------------- #
def _confidence_word(prob: float, threshold: float) -> str:
    if prob < threshold:
        return "below threshold (not flagged)"
    if prob >= 0.85:
        return "high"
    if prob >= 0.60:
        return "moderate"
    return "low-moderate (just above threshold)"


def build_prediction_rows(probs: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    """One row per label, sorted by probability descending."""
    rows = []
    for i, label in enumerate(LABELS):
        p = float(probs[i])
        t = float(thresholds[i])
        rows.append({
            "label": label,
            "probability": round(p, 3),
            "threshold": round(t, 3),
            "flagged": p >= t,
            "model_confidence": _confidence_word(p, t),
        })
    return sorted(rows, key=lambda r: r["probability"], reverse=True)


# --------------------------------------------------------------------------- #
# Retrieval                                                                   #
# --------------------------------------------------------------------------- #
def retrieve_context(retriever: Retriever, rows: list[dict], top_k: int) -> list[dict]:
    """Retrieve snippets for flagged findings (or the top-3 if none flagged),
    always including the limitations + disclaimer notes."""
    flagged = [r["label"] for r in rows if r["flagged"]]
    query_labels = flagged or [r["label"] for r in rows[:3]]

    chunks: dict[str, dict] = {}
    for label in query_labels:
        query = f"{label.replace('_', ' ')} chest x-ray definition, features, caveats and model limitations"
        for c in retriever.search(query, top_k=3):
            chunks[c["id"]] = c
    for c in retriever.get_by_source(LIMITATIONS_SOURCE):
        chunks[c["id"]] = c

    ranked = sorted(chunks.values(), key=lambda c: c.get("score", 0.0), reverse=True)
    return ranked[: max(top_k, len(retriever.get_by_source(LIMITATIONS_SOURCE)) + 4)]


def _format_snippets(chunks: list[dict]) -> str:
    return "\n".join(f"[{c['id']}] ({c['title']}): {c['text']}" for c in chunks)


def _format_predictions(rows: list[dict]) -> str:
    lines = []
    for r in rows:
        flag = "FLAGGED" if r["flagged"] else "not flagged"
        lines.append(
            f"- {r['label']}: prob={r['probability']:.3f} (threshold {r['threshold']:.3f}, "
            f"{flag}, model confidence: {r['model_confidence']})"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# LLM call                                                                    #
# --------------------------------------------------------------------------- #
def _call_llm(cfg, rows: list[dict], chunks: list[dict]) -> dict:
    import anthropic

    user = (
        "MODEL PREDICTIONS (14 findings, independent sigmoid probabilities):\n"
        f"{_format_predictions(rows)}\n\n"
        "KNOWLEDGE SNIPPETS (cite these by id; do not use outside knowledge):\n"
        f"{_format_snippets(chunks)}\n\n"
        "TASK: Write the interpretation as JSON matching the required schema. Include one `findings` "
        "entry for each FLAGGED finding (and, if none are flagged, for the top 1–2 by probability). "
        "Tie `assessment` wording to the probability and threshold, cite supporting snippet ids, list "
        "key `caveats` (label noise, imbalance, projection/quality limits where relevant), and put the "
        "non-diagnostic disclaimer in `disclaimer`."
    )

    client = anthropic.Anthropic()
    # Opus 4.8: adaptive thinking, no temperature/top_p; structured JSON output.
    response = client.messages.create(
        model=cfg.llm.model,
        max_tokens=cfg.llm.max_tokens,
        thinking={"type": "adaptive"},
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user}],
        output_config={"format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
    )
    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    data["_meta"] = {"mode": "llm", "model": cfg.llm.model}
    return data


def _offline_summary(rows: list[dict], chunks: list[dict]) -> dict:
    """Deterministic, no-LLM summary built directly from snippets."""
    by_source = {c["source"]: c for c in chunks}
    flagged = [r for r in rows if r["flagged"]]

    findings = []
    for r in flagged or rows[:2]:
        src = r["label"].lower()
        snippet = by_source.get(src) or next(
            (c for c in chunks if c["source"] == src), None
        )
        cite = [snippet["id"]] if snippet else []
        basis = snippet["text"] if snippet else "No matching knowledge snippet was retrieved."
        findings.append({
            "label": r["label"],
            "probability": r["probability"],
            "model_confidence": r["model_confidence"],
            "assessment": (
                f"The model suggests a pattern that may be associated with {r['label']} "
                f"(probability {r['probability']:.2f}, {r['model_confidence']} confidence). "
                f"This is not a diagnosis. {basis}"
            ),
            "citations": cite,
        })

    impression = (
        "The model flagged: " + ", ".join(r["label"] for r in flagged) + "."
        if flagged
        else "The model did not flag any of the 14 findings above their decision thresholds."
    )
    caveats = [
        "Labels in ChestX-ray14 were text-mined from reports and are noisy. [00_about_chestxray14#2]",
        "Thresholds are tuned for F1 and are not calibrated probabilities. [01_limitations_and_disclaimer#3]",
    ]
    return {
        "overall_impression": impression,
        "findings": findings,
        "caveats": caveats,
        "disclaimer": DISCLAIMER,
        "_meta": {"mode": "offline_template"},
    }


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #
def generate_interpretation(
    cfg,
    probs: np.ndarray,
    thresholds: np.ndarray,
    retriever: Optional[Retriever] = None,
) -> dict:
    """Produce a grounded, cited interpretation dict for one study's predictions."""
    if retriever is None:
        retriever = Retriever(cfg)

    rows = build_prediction_rows(probs, thresholds)
    chunks = retrieve_context(retriever, rows, cfg.rag.top_k)

    have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if have_key:
        try:
            result = _call_llm(cfg, rows, chunks)
        except Exception as exc:  # noqa: BLE001 - fall back gracefully on any LLM error
            if not cfg.llm.offline_fallback:
                raise
            logger.warning("LLM call failed (%s); using offline templated summary.", exc)
            result = _offline_summary(rows, chunks)
    elif cfg.llm.offline_fallback:
        logger.info("No ANTHROPIC_API_KEY set; using offline templated summary.")
        result = _offline_summary(rows, chunks)
    else:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set and llm.offline_fallback is false. "
            "Set the key or enable the fallback."
        )

    result["predictions"] = rows
    result["retrieved"] = [{"id": c["id"], "score": round(c.get("score", 0.0), 3)} for c in chunks]
    return result


def render_text(result: dict) -> str:
    """Render an interpretation dict to a readable, cited text block."""
    lines = ["=== Predicted findings interpretation ===", "", result["overall_impression"], ""]
    for f in result.get("findings", []):
        cites = " ".join(f"[{c}]" for c in f.get("citations", []))
        lines.append(f"- {f['label']} (p={f['probability']:.2f}, {f['model_confidence']})")
        lines.append(f"    {f['assessment']} {cites}".rstrip())
    if result.get("caveats"):
        lines += ["", "Caveats:"]
        lines += [f"  - {c}" for c in result["caveats"]]
    lines += ["", f"DISCLAIMER: {result['disclaimer']}"]
    mode = result.get("_meta", {}).get("mode", "?")
    lines += ["", f"(generated via: {mode})"]
    return "\n".join(lines)
