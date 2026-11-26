"""Shared LLM stage execution helpers for hierarchical Hyperpriors."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

from hypergoal.optimization.hyperpriors.actions import write_validated_artifact_json
from hypergoal.optimization.hyperpriors.artifacts.io import (
    build_llm_parse_error_payload,
    build_llm_request_artifact,
    build_llm_response_meta_payload,
    cap_text_for_artifact,
    write_artifact_json,
)
from hypergoal.optimization.hyperpriors.config import HyperpriorsConfig
from hypergoal.optimization.hyperpriors.llm.config import HyperpriorsLLMRuntimeConfig
from hypergoal.optimization.hyperpriors.llm.errors import (
    HyperpriorsSchemaValidationError,
    HyperpriorsTransportError,
)
from hypergoal.optimization.hyperpriors.llm.executor import StructuredOutputExecutor
from hypergoal.optimization.hyperpriors.llm.schema_validation import load_schema
from hypergoal.optimization.hyperpriors.prompts import build_prompted_llm_request
from hypergoal.optimization.hyperpriors.prompts.loader import load_prompt_bundle

_PROMPT_STRATEGY = "hierarchical"


@dataclass(frozen=True, slots=True)
class HierarchicalStageExecutor:
    """Stage executor that owns prompt loading, LLM calls, and LLM I/O audit artifacts."""

    config: HyperpriorsConfig
    runtime_config: HyperpriorsLLMRuntimeConfig
    executor: StructuredOutputExecutor

    def execute(
        self,
        *,
        stage_name: str,
        variables,
        generation: int,
        stage_dir: Path | None,
        now: str,
        run_id: str,
        post_schema_validator: Callable[[dict[str, object]], None] | None = None,
    ) -> dict[str, object]:
        manifest = load_prompt_bundle(
            strategy=_PROMPT_STRATEGY,
            version=stage_name,
        ).manifest
        prompt_variables = {
            key: value
            for key, value in variables.items()
            if key in manifest.allowed_vars
        }
        request = build_prompted_llm_request(
            strategy=_PROMPT_STRATEGY,
            version=stage_name,
            variables=prompt_variables,
            run_id=run_id,
            generation=generation,
            model=self.runtime_config.model,
            max_output_tokens=self.runtime_config.max_output_tokens,
            temperature=self.runtime_config.temperature,
            seed=None,
            timeout_s=self.runtime_config.timeout_s,
            reasoning_effort=self.runtime_config.reasoning_effort,
            metadata={
                "hypergoal_component": "hyperpriors",
                "hyperpriors_strategy": _PROMPT_STRATEGY,
                "hyperpriors_backend": "llm",
                "hierarchical_stage": stage_name,
            },
        )
        self._write_request_artifacts(stage_dir=stage_dir, request=request, now=now)
        response_schema = load_schema(manifest.response_contract.schema_filename)
        try:
            execution = self.executor.generate(
                request=request,
                response_schema=response_schema,
                post_schema_validator=post_schema_validator,
            )
        except HyperpriorsSchemaValidationError as exc:
            self._write_parse_failure_artifacts(
                stage_dir=stage_dir,
                request=request,
                error=exc,
                now=now,
            )
            raise
        except HyperpriorsTransportError as exc:
            self._write_transport_failure_artifacts(
                stage_dir=stage_dir,
                error=exc,
            )
            raise
        response = execution.response
        self._write_response_artifacts(
            stage_dir=stage_dir,
            request=request,
            response=response,
            repair_attempts=execution.repair_attempts,
            now=now,
        )
        return response.content_json

    def _write_request_artifacts(
        self, *, stage_dir: Path | None, request, now: str
    ) -> None:
        if not (
            self.config.audit_enabled
            and self.config.audit_capture_llm_io
            and stage_dir is not None
        ):
            return
        write_validated_artifact_json(
            stage_dir / "llm_request.json",
            payload=build_llm_request_artifact(
                request=request,
                created_at_utc=now,
                excerpt_chars=self.config.audit_prompt_excerpt_chars,
            ),
            schema_filename="llm_request.schema.json",
        )
        if self.config.audit_capture_llm_prompt_text:
            (stage_dir / "llm_system_prompt.txt").write_text(
                request.system_prompt,
                encoding="utf-8",
            )
            (stage_dir / "llm_user_prompt.txt").write_text(
                request.user_prompt,
                encoding="utf-8",
            )

    def _write_response_artifacts(
        self,
        *,
        stage_dir: Path | None,
        request,
        response,
        repair_attempts: int,
        now: str,
    ) -> None:
        if not (
            self.config.audit_enabled
            and self.config.audit_capture_llm_io
            and stage_dir is not None
        ):
            return
        write_artifact_json(
            stage_dir / "llm_response.json",
            response.content_json,
            sort_keys=False,
        )
        write_validated_artifact_json(
            stage_dir / "llm_response_meta.json",
            payload=build_llm_response_meta_payload(
                request=request,
                response=response,
                repair_attempts=repair_attempts,
                created_at_utc=now,
                parse_success=True,
                validation_success=True,
            ),
            schema_filename="llm_response_meta.schema.json",
        )
        raw_text = (
            response.raw_content
            if isinstance(response.raw_content, str)
            else json.dumps(response.content_json)
        )
        capped, _truncated = cap_text_for_artifact(raw_text)
        (stage_dir / "llm_response_raw.txt").write_text(capped, encoding="utf-8")

    def _write_parse_failure_artifacts(
        self,
        *,
        stage_dir: Path | None,
        request,
        error: HyperpriorsSchemaValidationError,
        now: str,
    ) -> None:
        if not (
            self.config.audit_enabled
            and self.config.audit_capture_llm_io
            and stage_dir is not None
        ):
            return
        raw_text = error.raw_content or ""
        capped, truncated = cap_text_for_artifact(raw_text or "{}")
        (stage_dir / "llm_response_raw.txt").write_text(capped, encoding="utf-8")
        write_validated_artifact_json(
            stage_dir / "llm_parse_error.json",
            payload=build_llm_parse_error_payload(
                run_id=request.run_id,
                generation=request.generation,
                created_at_utc=now,
                error=error,
                truncated=truncated,
            ),
            schema_filename="llm_parse_error.schema.json",
        )

    def _write_transport_failure_artifacts(
        self,
        *,
        stage_dir: Path | None,
        error: HyperpriorsTransportError,
    ) -> None:
        if not (
            self.config.audit_enabled
            and self.config.audit_capture_llm_io
            and stage_dir is not None
            and error.raw_content is not None
        ):
            return
        capped, _truncated = cap_text_for_artifact(error.raw_content)
        (stage_dir / "llm_response_raw.txt").write_text(capped, encoding="utf-8")
