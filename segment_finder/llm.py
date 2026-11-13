"""LLM enrichment: turn a rule-based segment characterisation into a readable
persona narrative.

Enrichment is ON BY DEFAULT and ships with three first-class backends:

    claude   -> anthropic/claude-opus-4-7
    gemini   -> gemini/gemini-4-argon
    gpt       -> openai/gpt-5.5

The rule-based core (segmentation + profiling) never depends on any of this.
If DSPy / the provider SDK / an API key is missing, enrichment degrades
gracefully: `llm_profile` stays None and a note is recorded. dspy is imported
lazily so this module (and the test suite) load without it installed.
"""

from __future__ import annotations

from typing import Callable, Optional

from .models import FeatureType, LLMProfile, Segment, SegmentationResult

# Friendly alias -> LiteLLM/DSPy model string. Edit here to retarget a provider.
BACKEND_MODELS: dict[str, str] = {
    "claude": "anthropic/claude-opus-4-7",
    "gemini": "gemini/gemini-4-argon",
    "gpt": "openai/gpt-5.5",
}
DEFAULT_BACKEND = "claude"


def resolve_backend(backend: Optional[str]) -> str:
    """Map an alias or raw model string to a concrete model string."""
    if backend is None:
        backend = DEFAULT_BACKEND
    return BACKEND_MODELS.get(backend, backend)


def _segment_brief(seg: Segment, feature_names: list[str]) -> str:
    """Compact, model-friendly summary of one segment's rule-based stats."""
    lines = [f"Segment size: {seg.size} users ({seg.share_pct}% of the dataset).", "Distinctive features:"]
    for fp in seg.distinctive_features:
        if fp.feature_type == FeatureType.NUMERIC:
            lines.append(f"  - {fp.name}: runs {fp.direction} ({fp.detail})")
        else:
            lines.append(f"  - {fp.name}: {fp.direction} on {fp.detail}")
    lines.append(f"Auto label: {seg.label}")
    lines.append(f"All features measured: {', '.join(feature_names)}")
    return "\n".join(lines)


def _build_signature():
    """Construct the DSPy signature lazily (only when dspy is available)."""
    import dspy  # noqa: F401  (imported lazily on purpose)

    class SegmentPersona(dspy.Signature):
        """Write a grounded, non-stereotyping persona for a behavioural segment.

        Base every statement on the supplied statistics. Do not invent
        demographics that were not measured. The persona is a hypothesis for an
        analyst to react to, not a description of real individuals.
        """

        segment_brief: str = dspy.InputField(desc="Rule-based statistics for one segment.")
        name: str = dspy.OutputField(desc="A short, neutral, non-stereotyping segment name (3-5 words).")
        summary: str = dspy.OutputField(desc="2-3 sentence narrative grounded in the stats.")
        characteristics: str = dspy.OutputField(desc="3-5 bullet points, one per line, prefixed '- '.")
        likely_needs: str = dspy.OutputField(desc="2-4 product/research needs, one per line, prefixed '- '.")
        recommended_actions: str = dspy.OutputField(desc="2-4 next research steps, one per line, prefixed '- '.")

    return SegmentPersona


def _split_bullets(text: str) -> list[str]:
    out: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip().lstrip("-*•").strip()
        if line:
            out.append(line)
    return out


def _default_generator(model: str) -> Callable[[str], dict]:
    """Return a callable that maps a segment brief to raw persona fields via DSPy."""
    import dspy

    lm = dspy.LM(model)
    dspy.configure(lm=lm)
    predictor = dspy.ChainOfThought(_build_signature())

    def generate(brief: str) -> dict:
        pred = predictor(segment_brief=brief)
        return {
            "name": pred.name,
            "summary": pred.summary,
            "characteristics": pred.characteristics,
            "likely_needs": pred.likely_needs,
            "recommended_actions": pred.recommended_actions,
        }

    return generate


def enrich_segments(
    result: SegmentationResult,
    backend: Optional[str] = DEFAULT_BACKEND,
    generator: Optional[Callable[[str], dict]] = None,
) -> SegmentationResult:
    """Attach an LLMProfile to each segment in `result`.

    `generator` lets callers (and tests) inject a function that turns a brief
    into raw persona fields, bypassing DSPy entirely. When omitted, a DSPy
    ChainOfThought predictor is built for the resolved backend.
    """
    model = resolve_backend(backend)

    if generator is None:
        try:
            generator = _default_generator(model)
        except Exception as exc:  # dspy missing, bad key, provider error
            result.notes.append(
                f"LLM enrichment skipped ({type(exc).__name__}: {exc}). "
                "Install an extra (e.g. 'pip install segment-finder[llm]') and set the provider API key."
            )
            result.llm_backend = None
            return result

    enriched = 0
    for seg in result.segments:
        brief = _segment_brief(seg, result.feature_names)
        try:
            raw = generator(brief)
        except Exception as exc:
            result.notes.append(f"LLM enrichment failed on segment {seg.id} ({type(exc).__name__}).")
            continue
        seg.llm_profile = LLMProfile(
            name=str(raw.get("name", "")).strip() or seg.label,
            summary=str(raw.get("summary", "")).strip(),
            characteristics=_split_bullets(raw.get("characteristics", "")),
            likely_needs=_split_bullets(raw.get("likely_needs", "")),
            recommended_actions=_split_bullets(raw.get("recommended_actions", "")),
            backend=model,
        )
        enriched += 1

    result.llm_backend = model if enriched else None
    if enriched:
        result.notes.append(f"LLM enrichment applied to {enriched} segment(s) via {model}.")
    return result
