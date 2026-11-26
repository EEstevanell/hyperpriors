"""Runtime evaluation stack.

Public entry points:
- Executors: `ProcessExecutor`, `InlineExecutor`
- Evaluators: `CrossValidationEvaluator`, `HoldoutEvaluator`
"""

from __future__ import annotations

from hypergoal.runtime.evaluation.cv import (
    CrossValidationEvaluator,
    CrossValidationConfig,
)
from hypergoal.runtime.evaluation.evaluator import (
    EvaluationFailure,
    EvaluationResult,
    EvaluationSuccess,
    Evaluator,
    IsolatedEvaluator,
)
from hypergoal.runtime.evaluation.executor import (
    ExecutionResult,
    ExecutionStatus,
    Executor,
    InlineExecutor,
    ProcessExecutor,
)
from hypergoal.runtime.evaluation.io import (
    EvaluationIOConfig,
    EvaluationWorkspace,
    evaluation_workspace,
    reap_stale_scratch,
)
from hypergoal.runtime.evaluation.holdout import HoldoutConfig, HoldoutEvaluator
from hypergoal.runtime.evaluation.stratification import StratifyMode

__all__ = [
    # Executor API
    "ExecutionStatus",
    "ExecutionResult",
    "Executor",
    "InlineExecutor",
    "ProcessExecutor",
    # Evaluation I/O
    "EvaluationIOConfig",
    "EvaluationWorkspace",
    "evaluation_workspace",
    "reap_stale_scratch",
    # Evaluation ADT + protocol
    "EvaluationSuccess",
    "EvaluationFailure",
    "EvaluationResult",
    "Evaluator",
    "IsolatedEvaluator",
    "StratifyMode",
    # Concrete evaluators
    "CrossValidationConfig",
    "CrossValidationEvaluator",
    "HoldoutConfig",
    "HoldoutEvaluator",
]
