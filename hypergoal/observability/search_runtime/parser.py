"""Interactive command parser."""

from __future__ import annotations

from dataclasses import dataclass

_METHOD_VALUES: set[str] = {
    "pipe_node",
    "pipe_transition",
    "categorical",
    "choice",
    "boolean",
    "continuous",
    "discrete",
}


@dataclass(frozen=True, slots=True)
class CommandAction:
    """Typed command action from raw command text."""

    kind: str
    ok: bool
    message: str
    metadata: dict[str, object]


_HELP_TEXT = (
    "Commands: help | pipelines on|off | inspect <selector>|clear | "
    "model on|off|generation <current|int> | graph on|off | "
    "explorer base|effective|list|show|targets|target|trace|diff|graph|select|open|detail|back "
    "| top on|off | errors on|off | stop"
)
_MODEL_MIGRATION_HINT = (
    "Model explorer commands moved to `explorer ...` "
    "(e.g., `explorer list`, `explorer targets generation=current`)."
)


def parse_command(raw_command: str) -> CommandAction:
    raw = raw_command.strip()
    if not raw:
        return CommandAction(
            kind="invalid",
            ok=False,
            message="empty command",
            metadata={},
        )

    head, *tail = raw.split()
    cmd = head.lower()

    if cmd == "help":
        if tail:
            return _invalid("help does not accept arguments")
        return CommandAction(kind="help", ok=True, message=_HELP_TEXT, metadata={})

    if cmd == "stop":
        if tail:
            return _invalid("stop does not accept arguments")
        return CommandAction(
            kind="stop",
            ok=True,
            message="graceful stop requested",
            metadata={},
        )

    if cmd in {"pipelines", "top", "errors", "graph"}:
        if len(tail) != 1 or tail[0].lower() not in {"on", "off"}:
            return _invalid(f"{cmd} requires on|off")
        enabled = tail[0].lower() == "on"
        return CommandAction(
            kind=f"{cmd}_toggle",
            ok=True,
            message=f"{cmd}={'on' if enabled else 'off'}",
            metadata={"enabled": enabled},
        )

    if cmd == "model":
        return _parse_model_command(tail)

    if cmd == "explorer":
        return _parse_explorer_command(tail)

    if cmd == "inspect":
        if len(tail) != 1:
            return _invalid("inspect requires <selector>")
        selector = tail[0]
        lowered = selector.lower()
        if lowered == "clear":
            return CommandAction(
                kind="inspect_clear",
                ok=True,
                message="inspect cleared",
                metadata={},
            )

        if lowered.startswith("seq:"):
            seq_value = lowered.removeprefix("seq:")
            if not seq_value.isdigit():
                return _invalid("inspect seq:<int> expects an integer")
            return CommandAction(
                kind="inspect",
                ok=True,
                message=f"inspect seq:{int(seq_value)}",
                metadata={"selector_type": "seq", "selector_value": int(seq_value)},
            )

        if lowered.startswith("hash:"):
            prefix = lowered.removeprefix("hash:").strip()
            if not prefix:
                return _invalid("inspect hash:<prefix> requires non-empty prefix")
            return CommandAction(
                kind="inspect",
                ok=True,
                message=f"inspect hash:{prefix}",
                metadata={"selector_type": "hash", "selector_value": prefix},
            )

        if selector.isdigit():
            return CommandAction(
                kind="inspect",
                ok=True,
                message=f"inspect seq:{int(selector)}",
                metadata={"selector_type": "seq", "selector_value": int(selector)},
            )

        return CommandAction(
            kind="inspect",
            ok=True,
            message=f"inspect hash:{selector}",
            metadata={"selector_type": "hash", "selector_value": selector},
        )

    return _invalid(f"unknown command: {raw}")


def _parse_model_command(tail: list[str]) -> CommandAction:
    if not tail:
        return _invalid(
            "model requires on|off|generation <current|int>. " + _MODEL_MIGRATION_HINT
        )

    if len(tail) == 1 and tail[0].lower() in {"on", "off"}:
        enabled = tail[0].lower() == "on"
        return CommandAction(
            kind="model_toggle",
            ok=True,
            message=f"model={'on' if enabled else 'off'}",
            metadata={"enabled": enabled},
        )

    sub = tail[0].lower()
    if sub == "generation":
        if len(tail) != 2:
            return _invalid("model generation <current|int>")
        generation = _parse_generation_token(tail[1], allow_current=True)
        if generation is None:
            return _invalid("model generation <current|int>")
        return CommandAction(
            kind="model_generation_select",
            ok=True,
            message=f"model generation={tail[1].lower()}",
            metadata={"generation": generation},
        )

    if sub in {
        "current",
        "list",
        "show",
        "contexts",
        "trace",
        "diff",
        "jump",
        "detail",
        "back",
    }:
        return _invalid(_MODEL_MIGRATION_HINT)

    return _invalid(
        "model requires on|off|generation <current|int>. " + _MODEL_MIGRATION_HINT
    )


def _parse_explorer_command(tail: list[str]) -> CommandAction:
    if not tail:
        return _invalid(
            "explorer requires base|effective|list|show|targets|target|trace|diff|graph|select|open|detail|back"
        )

    sub = tail[0].lower()

    if sub in {"base", "effective"}:
        if len(tail) != 1:
            return _invalid(f"explorer {sub}")
        return CommandAction(
            kind=f"explorer_{sub}",
            ok=True,
            message=f"explorer {sub}",
            metadata={},
        )

    if sub == "list":
        if len(tail) > 2:
            return _invalid("explorer list [limit=<int>]")
        options = _parse_kv_options(tail[1:])
        if options is None:
            return _invalid("explorer list [limit=<int>]")
        if set(options) - {"limit"}:
            return _invalid("explorer list only supports limit=<int>")
        limit = _parse_optional_positive_int(options, key="limit")
        if limit is ...:
            return _invalid("explorer list limit must be a positive integer")
        return CommandAction(
            kind="explorer_list",
            ok=True,
            message="explorer list",
            metadata={"limit": limit},
        )

    if sub == "show":
        options = _parse_exact_kv_options(
            tail[1:],
            required={"generation"},
            optional=set(),
            usage="explorer show generation=<current|int>",
        )
        if options is None:
            return _invalid("explorer show generation=<current|int>")
        generation = _parse_generation_token(options["generation"], allow_current=True)
        if generation is None:
            return _invalid("explorer show generation=<current|int>")
        return CommandAction(
            kind="explorer_show",
            ok=True,
            message=f"explorer show generation={options['generation']}",
            metadata={"generation": generation},
        )

    if sub in {"contexts", "targets"}:
        options = _parse_exact_kv_options(
            tail[1:],
            required={"generation"},
            optional={"method", "min_abs", "limit"},
            usage=(
                "explorer targets generation=<current|int> "
                "[method=<name>] [min_abs=<float>] [limit=<int>]"
            ),
        )
        if options is None:
            return _invalid(
                "explorer targets generation=<current|int> "
                "[method=<name>] [min_abs=<float>] [limit=<int>]"
            )
        generation = _parse_generation_token(options["generation"], allow_current=True)
        if generation is None:
            return _invalid("explorer targets generation=<current|int>")
        method = options.get("method")
        if method is not None:
            method = method.strip().lower()
            if method not in _METHOD_VALUES:
                return _invalid(
                    "explorer targets method must be one of: "
                    "pipe_node, pipe_transition, categorical, choice, boolean, continuous, discrete"
                )
        min_abs = _parse_optional_float(options, key="min_abs")
        if min_abs is ...:
            return _invalid("explorer targets min_abs must be a float")
        limit = _parse_optional_positive_int(options, key="limit")
        if limit is ...:
            return _invalid("explorer targets limit must be a positive integer")
        return CommandAction(
            kind="explorer_contexts",
            ok=True,
            message=f"explorer targets generation={options['generation']}",
            metadata={
                "generation": generation,
                "method": method,
                "min_abs": min_abs,
                "limit": limit,
            },
        )

    if sub == "target":
        options = _parse_exact_kv_options(
            tail[1:],
            required={"target"},
            optional=set(),
            usage="explorer target target=<target>",
        )
        if options is None:
            return _invalid("explorer target target=<target>")
        target = options["target"].strip()
        if not target:
            return _invalid("explorer target target=<target> requires non-empty key")
        return CommandAction(
            kind="explorer_target",
            ok=True,
            message=f"explorer target target={target}",
            metadata={"target": target},
        )

    if sub == "trace":
        options = _parse_exact_kv_options(
            tail[1:],
            required={"target"},
            optional={"from", "to", "limit"},
            usage=(
                "explorer trace target=<target> [from=<gen|current>] "
                "[to=<gen|current>] [limit=<int>]"
            ),
        )
        if options is None:
            options = _parse_exact_kv_options(
                tail[1:],
                required={"context"},
                optional={"from", "to", "limit"},
                usage=(
                    "explorer trace target=<target> [from=<gen|current>] "
                    "[to=<gen|current>] [limit=<int>]"
                ),
            )
        if options is None:
            return _invalid(
                "explorer trace target=<target> [from=<gen|current>] "
                "[to=<gen|current>] [limit=<int>]"
            )
        raw_target = options.get("target") or options.get("context") or ""
        if not raw_target.strip():
            return _invalid("explorer trace target=<target> requires non-empty key")
        from_generation = _parse_optional_generation(options, key="from")
        if from_generation is ...:
            return _invalid("explorer trace from=<gen|current>")
        to_generation = _parse_optional_generation(options, key="to")
        if to_generation is ...:
            return _invalid("explorer trace to=<gen|current>")
        limit = _parse_optional_positive_int(options, key="limit")
        if limit is ...:
            return _invalid("explorer trace limit must be a positive integer")
        return CommandAction(
            kind="explorer_trace",
            ok=True,
            message=f"explorer trace target={raw_target}",
            metadata={
                "target": raw_target,
                "from_generation": from_generation,
                "to_generation": to_generation,
                "limit": limit,
            },
        )

    if sub == "diff":
        options = _parse_exact_kv_options(
            tail[1:],
            required={"from", "to"},
            optional={"limit"},
            usage="explorer diff from=<int> to=<int> [limit=<int>]",
        )
        if options is None:
            return _invalid("explorer diff from=<int> to=<int> [limit=<int>]")
        if not options["from"].isdigit() or not options["to"].isdigit():
            return _invalid(
                "explorer diff from=<int> to=<int> expects integer generations"
            )
        limit = _parse_optional_positive_int(options, key="limit")
        if limit is ...:
            return _invalid("explorer diff limit must be a positive integer")
        return CommandAction(
            kind="explorer_diff",
            ok=True,
            message=f"explorer diff from={options['from']} to={options['to']}",
            metadata={
                "gen_a": int(options["from"]),
                "gen_b": int(options["to"]),
                "limit": limit,
            },
        )

    if sub == "graph":
        options = _parse_exact_kv_options(
            tail[1:],
            required={"generation"},
            optional={"mode", "metric", "top_k", "min_p", "svg"},
            usage=(
                "explorer graph generation=<current|int> "
                "[mode=<overlay|space|explored>] [metric=<empirical|model>] "
                "[top_k=<int>] [min_p=<float>] "
                "[svg=<on|off>]"
            ),
        )
        if options is None:
            return _invalid(
                "explorer graph generation=<current|int> "
                "[mode=<overlay|space|explored>] [metric=<empirical|model>] "
                "[top_k=<int>] [min_p=<float>] "
                "[svg=<on|off>]"
            )
        generation = _parse_generation_token(options["generation"], allow_current=True)
        if generation is None:
            return _invalid("explorer graph generation=<current|int>")
        graph_mode = options.get("mode", "overlay").strip().lower()
        if graph_mode not in {"overlay", "space", "explored"}:
            return _invalid("explorer graph mode must be overlay|space|explored")
        metric_raw = options.get("metric", "empirical").strip().lower()
        if metric_raw not in {"empirical", "model"}:
            return _invalid("explorer graph metric must be empirical|model")
        top_k = _parse_optional_positive_int(options, key="top_k")
        if top_k is ...:
            return _invalid("explorer graph top_k must be a positive integer")
        min_p = _parse_optional_float(options, key="min_p")
        if min_p is ...:
            return _invalid("explorer graph min_p must be a float in [0,1]")
        if isinstance(min_p, float) and min_p > 1.0:
            return _invalid("explorer graph min_p must be a float in [0,1]")

        svg_enabled = True
        if "svg" in options:
            svg_value = options["svg"].strip().lower()
            if svg_value not in {"on", "off"}:
                return _invalid("explorer graph svg must be on|off")
            svg_enabled = svg_value == "on"

        return CommandAction(
            kind="explorer_graph",
            ok=True,
            message=f"explorer graph generation={options['generation']}",
            metadata={
                "generation": generation,
                "graph_mode": graph_mode,
                "metric": metric_raw,
                "top_k": top_k,
                "min_p": min_p,
                "svg_enabled": svg_enabled,
            },
        )

    if sub in {"select", "open"}:
        if len(tail) != 2 or not tail[1].isdigit():
            return _invalid(f"explorer {sub} <row_index> expects a positive integer")
        row_index = int(tail[1])
        if row_index <= 0:
            return _invalid(f"explorer {sub} <row_index> expects a positive integer")
        return CommandAction(
            kind=f"explorer_{sub}",
            ok=True,
            message=f"explorer {sub} {row_index}",
            metadata={"row_index": row_index},
        )

    if sub == "detail":
        if len(tail) != 2 or tail[1].lower() not in {"on", "off"}:
            return _invalid("explorer detail on|off")
        enabled = tail[1].lower() == "on"
        return CommandAction(
            kind="explorer_detail_toggle",
            ok=True,
            message=f"explorer detail={'on' if enabled else 'off'}",
            metadata={"enabled": enabled},
        )

    if sub == "back":
        if len(tail) != 1:
            return _invalid("explorer back does not accept arguments")
        return CommandAction(
            kind="explorer_back",
            ok=True,
            message="explorer back",
            metadata={},
        )

    return _invalid(
        "explorer requires base|effective|list|show|targets|target|trace|diff|graph|select|open|detail|back"
    )


def _parse_generation_token(token: str, *, allow_current: bool) -> int | str | None:
    candidate = token.strip().lower()
    if allow_current and candidate == "current":
        return "current"
    if candidate.isdigit():
        return int(candidate)
    return None


def _parse_kv_options(tokens: list[str]) -> dict[str, str] | None:
    options: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            return None
        key, value = token.split("=", 1)
        key = key.strip().lower()
        value = value.strip()
        if not key or not value:
            return None
        options[key] = value
    return options


def _parse_exact_kv_options(
    tokens: list[str],
    *,
    required: set[str],
    optional: set[str],
    usage: str,
) -> dict[str, str] | None:
    options = _parse_kv_options(tokens)
    if options is None:
        return None
    missing = required - set(options)
    if missing:
        return None
    allowed = required | optional
    if set(options) - allowed:
        return None
    if not options and usage:
        return None
    return options


def _parse_optional_float(
    options: dict[str, str], *, key: str
) -> float | None | object:
    if key not in options:
        return None
    raw = options[key]
    try:
        value = float(raw)
    except ValueError:
        return ...
    if value < 0.0:
        return ...
    return value


def _parse_optional_positive_int(
    options: dict[str, str], *, key: str
) -> int | None | object:
    if key not in options:
        return None
    raw = options[key]
    if not raw.isdigit():
        return ...
    value = int(raw)
    if value <= 0:
        return ...
    return value


def _parse_optional_generation(
    options: dict[str, str], *, key: str
) -> int | str | None | object:
    if key not in options:
        return None
    value = _parse_generation_token(options[key], allow_current=True)
    if value is None:
        return ...
    return value


def _invalid(message: str) -> CommandAction:
    return CommandAction(kind="invalid", ok=False, message=message, metadata={})
