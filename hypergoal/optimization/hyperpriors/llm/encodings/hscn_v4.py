"""HSCN-v4 prompt artifact encoder for grouped Tier-1 action surfaces."""

from __future__ import annotations

import json
import math

from hypergoal.optimization.hyperpriors.llm.action_surface_utils import (
    require_categorical_target_family,
)
from hypergoal.optimization.hyperpriors.llm.encodings.types import (
    EncodedPromptArtifact,
    PromptArtifactKind,
    PromptArtifactPacket,
)
from hypergoal.optimization.hyperpriors.llm.errors import HyperpriorsConfigError


class HSCNV4PromptArtifactEncoder:
    """Encodes `action_surface` artifacts using grouped HSCN-v4 grammar."""

    def name(self) -> str:
        return "hscn_v4"

    def supports(self, *, kind: PromptArtifactKind) -> bool:
        return kind == "action_surface"

    def encode(self, *, packet: PromptArtifactPacket) -> EncodedPromptArtifact:
        if packet.kind != "action_surface":
            raise HyperpriorsConfigError(
                "hscn_v4 encoder only supports `action_surface` artifacts.",
                details={"artifact_kind": packet.kind},
            )
        payload = _coerce_action_surface_payload(packet.payload)
        lines, groups_count = _render_hscn_v4_lines(payload)
        text = "\n".join(lines)
        return EncodedPromptArtifact(
            kind=packet.kind,
            format_id=self.name(),
            text=text,
            stats={
                "targets": len(payload["targets"]),
                "groups": groups_count,
                "chars": len(text),
            },
        )


def _coerce_action_surface_payload(payload: object) -> dict[str, object]:
    if not isinstance(payload, dict):
        raise HyperpriorsConfigError(
            "Invalid action_surface payload for hscn_v4 encoder: expected object.",
            details={"payload_type": type(payload).__name__},
        )
    targets = payload.get("targets")
    if not isinstance(targets, list):
        raise HyperpriorsConfigError(
            "Invalid action_surface payload for hscn_v4 encoder: missing targets list.",
            details={"payload_keys": sorted(payload.keys())},
        )
    for item in targets:
        if not isinstance(item, dict):
            raise HyperpriorsConfigError(
                "Invalid action_surface target entry for hscn_v4 encoder.",
                details={"target_entry_type": type(item).__name__},
            )
    return payload


def _render_hscn_v4_lines(payload: dict[str, object]) -> tuple[list[str], int]:
    targets = payload["targets"]
    assert isinstance(targets, list)

    grouped: list[tuple[str, list[tuple[str, list[tuple[str, float]]]]]] = []
    group_index_by_algorithm: dict[str, int] = {}
    algorithm_weights: dict[str, float] = {}
    algorithm_order: list[str] = []
    parameter_target_count = 0

    for target in targets:
        assert isinstance(target, dict)
        name = target.get("target")
        options = target.get("options")
        if not isinstance(name, str) or not isinstance(options, list):
            raise HyperpriorsConfigError(
                "Invalid action_surface target payload for hscn_v4 encoder.",
                details={"target": target},
            )
        target_family = require_categorical_target_family(
            target_spec=target,
            context="hscn_v4",
        )
        option_entries = _coerce_option_entries(
            target=name,
            options=options,
        )

        if target_family == "algorithm_global":
            for algorithm_name, weight in option_entries:
                if algorithm_name not in algorithm_weights:
                    algorithm_order.append(algorithm_name)
                algorithm_weights[algorithm_name] = float(weight)
            continue

        algorithm = _algorithm_from_target(name, target_family=target_family)
        group_idx = group_index_by_algorithm.get(algorithm)
        if group_idx is None:
            group_idx = len(grouped)
            group_index_by_algorithm[algorithm] = group_idx
            grouped.append((algorithm, []))
        grouped[group_idx][1].append((name, option_entries))
        parameter_target_count += 1

    for algorithm, _group_targets in grouped:
        if algorithm not in algorithm_weights:
            algorithm_weights[algorithm] = 1.0
        if algorithm not in algorithm_order:
            algorithm_order.append(algorithm)

    lines: list[str] = [
        "HSCN-v4|chunk=tier1.global|kind=categorical_only|"
        f"targets={parameter_target_count}|groups={len(algorithm_order)}"
    ]
    grouped_map = {algorithm: target_items for algorithm, target_items in grouped}
    for algorithm in algorithm_order:
        lines.append(f"ALG|{algorithm}|{_format_weight(algorithm_weights[algorithm])}")
        for target_name, option_entries in grouped_map.get(algorithm, []):
            encoded_target = json.dumps(
                target_name, ensure_ascii=True, separators=(",", ":")
            )
            lines.append(
                f"TGT|{encoded_target}|"
                f"{json.dumps([[label, weight] for label, weight in option_entries], ensure_ascii=True, separators=(',', ':'))}"
            )
    return lines, len(algorithm_order)


def _coerce_option_entries(
    *,
    target: str,
    options: list[object],
) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for option in options:
        if isinstance(option, str):
            out.append((option, 1.0))
            continue
        if not isinstance(option, dict):
            raise HyperpriorsConfigError(
                "Invalid action_surface option payload for hscn_v4 encoder.",
                details={"target": target, "option_type": type(option).__name__},
            )
        label = option.get("label")
        weight = option.get("weight")
        if not isinstance(label, str):
            raise HyperpriorsConfigError(
                "Invalid action_surface option label for hscn_v4 encoder.",
                details={"target": target, "label_type": type(label).__name__},
            )
        if not isinstance(weight, (int, float)):
            raise HyperpriorsConfigError(
                "Invalid action_surface option weight for hscn_v4 encoder.",
                details={"target": target, "weight_type": type(weight).__name__},
            )
        weight_f = float(weight)
        if not math.isfinite(weight_f) or weight_f <= 0.0:
            raise HyperpriorsConfigError(
                "Invalid action_surface option weight for hscn_v4 encoder.",
                details={"target": target, "weight": weight},
            )
        out.append((label, weight_f))
    return out


def _format_weight(value: float) -> str:
    if not math.isfinite(value) or value <= 0.0:
        raise HyperpriorsConfigError(
            "Invalid algorithm weight for hscn_v4 encoder.",
            details={"weight": value},
        )
    rendered = f"{value:.6f}".rstrip("0").rstrip(".")
    if rendered == "":
        return "0"
    return rendered


def _algorithm_from_target(target: str, *, target_family: str) -> str:
    if target_family == "algorithm_edge":
        return "ALGORITHM_EDGE"
    if target_family == "algorithm_global":
        return "ALGORITHM_GLOBAL"
    head, pipe_sep, _ = target.partition("|")
    if pipe_sep:
        return head
    left, sep, _ = target.partition("_")
    if sep:
        return left
    return target
