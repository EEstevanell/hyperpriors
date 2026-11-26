"""Helpers for the previous generations' realized effective-policy effects.

The effect text here labels outcomes (realized, saturation, not applicable) and is
rendered into single-chunk prompts only; hierarchical prompts render effects through
``strategies/hierarchical/surface/effect_text.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path


def classify_realized_effect_status(effect: Mapping[str, object]) -> str:
    """Return the prompt-facing realized-effect outcome label for one effect."""

    achieved = effect.get("minimum_effect_achieved")
    if achieved is True:
        return "effect realized"
    if achieved is None:
        return "effect not applicable"
    if _is_base_saturation_limited(effect):
        return "effect limited by base saturation"
    return "effect not realized"


def _format_number(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.3g}"
    return "?"


def _format_odds_shift(value: object) -> str:
    if not isinstance(value, (int, float)):
        return "?"
    shift = float(value)
    if shift >= 1.0:
        return f"×{shift:.2f}"
    if shift <= 0.0:
        return "?"
    return f"÷{(1.0 / shift):.2f}"


def _summary_value(summary: object, key: str) -> object:
    if not isinstance(summary, dict):
        return None
    return summary.get(key)


def _first_defined(*values: object) -> object:
    for value in values:
        if value is not None:
            return value
    return None


def _format_effect_outcome(effect: Mapping[str, object]) -> str:
    return f"(outcome: {classify_realized_effect_status(effect)})"


def _is_base_saturation_limited(effect: Mapping[str, object]) -> bool:
    if effect.get("minimum_effect_achieved") is not False:
        return False
    if effect.get("effect_kind") not in {
        "categorical_odds_shift",
        "boolean_prior_shift",
    }:
        return False
    base_probability = _first_defined(
        effect.get("base_probability"),
        _summary_value(effect.get("base_summary"), "p_true"),
    )
    effective_probability = _first_defined(
        effect.get("effective_probability"),
        _summary_value(effect.get("effective_summary"), "p_true"),
    )
    if not isinstance(base_probability, (int, float)) or not isinstance(
        effective_probability, (int, float)
    ):
        return False
    return float(effective_probability) > float(base_probability)


def render_prior_realized_effects(
    gen_dir: Path | None,
    generation: int,
    *,
    max_effects: int = 16,
) -> str:
    """Return a compact text summary of the previous generation's realized effects.

    Reads effective_policy_summary.json and effective_policy_effects.json from
    gen_{generation-1:04d}/ inside the same artifacts tree as gen_dir.
    Returns a fixed fallback string when no prior generation or no file exists.

    The helper tries two locations for the files:
    - ``prior_gen_dir / "effective_policy_summary.json"`` (single_chunk layout)
    - ``prior_gen_dir / "final" / "effective_policy_summary.json"`` (hierarchical layout)
    """
    if gen_dir is None or generation == 0:
        return "No prior generation effects available."

    prior_gen_dir = gen_dir.parent / f"gen_{generation - 1:04d}"

    # Try single_chunk layout first, then hierarchical "final" sub-dir.
    summary_path = prior_gen_dir / "effective_policy_summary.json"
    effects_base = prior_gen_dir
    if not summary_path.exists():
        summary_path = prior_gen_dir / "final" / "effective_policy_summary.json"
        effects_base = prior_gen_dir / "final"

    if not summary_path.exists():
        return "No prior generation effects recorded."

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "No prior generation effects recorded."

    if summary.get("empty_normalized_plan"):
        return "Prior generation: plan was empty (no accepted actions were applied)."

    lines: list[str] = [
        f"Prior generation (gen {generation - 1}) realized effects"
        f" — {summary.get('touched_targets', 0)} touched targets:"
    ]

    effects_path = effects_base / "effective_policy_effects.json"
    effects: list[dict[str, object]] = []
    if effects_path.exists():
        try:
            payload = json.loads(effects_path.read_text(encoding="utf-8"))
            loaded_effects = payload.get("effects", [])
            if isinstance(loaded_effects, list):
                effects = loaded_effects
        except (OSError, json.JSONDecodeError):
            pass

    for effect in effects[:max_effects]:
        kind = effect.get("effect_kind", "")
        target = effect.get("target", "?")
        strength = effect.get("requested_strength") or "?"
        outcome_str = _format_effect_outcome(effect)

        if kind == "categorical_odds_shift":
            option_label = effect.get("option_label") or "?"
            odds_str = _format_odds_shift(effect.get("odds_ratio_shift"))
            lines.append(
                f"- {target}={option_label}: {strength} categorical odds shift"
                f" → odds {odds_str} {outcome_str}"
            )
        elif kind == "numeric_prior_shift":
            base_summary = effect.get("base_summary")
            effective_summary = effect.get("effective_summary")
            lines.append(
                f"- {target}: {strength} numeric prior"
                f" → mean {_format_number(_summary_value(base_summary, 'mean'))}"
                f"→{_format_number(_summary_value(effective_summary, 'mean'))},"
                f" dev {_format_number(_summary_value(base_summary, 'dev'))}"
                f"→{_format_number(_summary_value(effective_summary, 'dev'))}"
                f" {outcome_str}"
            )
        elif kind == "boolean_prior_shift":
            base_summary = effect.get("base_summary")
            effective_summary = effect.get("effective_summary")
            lines.append(
                f"- {target}: {strength} boolean prior"
                f" → p_true {_format_number(_first_defined(_summary_value(base_summary, 'p_true'), effect.get('base_probability')))}"
                f"→{_format_number(_first_defined(_summary_value(effective_summary, 'p_true'), effect.get('effective_probability')))}"
                f" {outcome_str}"
            )
        elif kind == "numeric_clamp":
            base_summary = effect.get("base_summary")
            effective_summary = effect.get("effective_summary")
            lines.append(
                f"- {target}: numeric clamp"
                f" → [{_format_number(_summary_value(base_summary, 'min'))}, {_format_number(_summary_value(base_summary, 'max'))}]"
                f"→[{_format_number(_summary_value(effective_summary, 'min'))}, {_format_number(_summary_value(effective_summary, 'max'))}]"
                f" {outcome_str}"
            )
        elif kind == "numeric_diversify":
            base_summary = effect.get("base_summary")
            effective_summary = effect.get("effective_summary")
            lines.append(
                f"- {target}: numeric diversify"
                f" → [{_format_number(_summary_value(base_summary, 'min'))}, {_format_number(_summary_value(base_summary, 'max'))}]"
                f"→[{_format_number(_summary_value(effective_summary, 'min'))}, {_format_number(_summary_value(effective_summary, 'max'))}]"
                f" {outcome_str}"
            )
        else:
            lines.append(
                f"- {target}: {kind} ({strength}, {classify_realized_effect_status(effect)})"
            )

    return "\n".join(lines)
