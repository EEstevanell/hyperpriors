"""Opt-in trainable transformers algorithms for `hypergoal_transformers`."""

from __future__ import annotations

# ruff: noqa: E402

from hypergoal_transformers._deps import require_finetune_dependencies

require_finetune_dependencies()

from hypergoal_transformers.finetune.causal_lm import *  # noqa: F403,E402
from hypergoal_transformers.finetune.causal_lm import (
    __all__ as _causal_lm_all,
)  # noqa: E402
from hypergoal_transformers.finetune.classifier import *  # noqa: F403,E402
from hypergoal_transformers.finetune.classifier import (
    __all__ as _classifier_all,
)  # noqa: E402
from hypergoal_transformers.finetune.seq2seq import *  # noqa: F403,E402
from hypergoal_transformers.finetune.seq2seq import (
    __all__ as _seq2seq_all,
)  # noqa: E402

__all__ = [*_classifier_all, *_causal_lm_all, *_seq2seq_all]
