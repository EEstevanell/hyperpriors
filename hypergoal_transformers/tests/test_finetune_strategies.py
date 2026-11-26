from __future__ import annotations

import pytest

from hypergoal_transformers.finetune.config import TrainConfig
from hypergoal_transformers.finetune.strategies import (
    PartialUnfreezeMixin,
    training_optimizer,
    training_scheduler,
)


def _train_config(**overrides: object) -> TrainConfig:
    values: dict[str, object] = {
        "train_batch_size": 2,
        "input_max_length": 64,
        "target_max_length": None,
        "learning_rate": 1.0,
        "epochs": 1,
        "weight_decay": 0.1,
        "warmup_ratio": 0.0,
        "gradient_accumulation_steps": 1,
        "optimizer": "adamw",
        "lr_scheduler": "linear",
    }
    values.update(overrides)
    return TrainConfig(**values)


def _scheduler_lrs(
    *,
    optimizer,
    scheduler,
    steps: int,
) -> list[float]:
    lrs: list[float] = []
    for _ in range(steps):
        optimizer.step()
        scheduler.step()
        lrs.append(float(optimizer.param_groups[0]["lr"]))
    return lrs


def test_training_optimizer_splits_decay_and_no_decay_groups_for_adamw() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = torch.nn.Linear(4, 4)
            self.LayerNorm = torch.nn.LayerNorm(4)

    model = _TinyModel()
    optimizer = training_optimizer(model, _train_config(optimizer="adamw"))

    assert len(optimizer.param_groups) == 2

    names_by_param_id = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    groups_by_decay = {
        float(group["weight_decay"]): {
            names_by_param_id[id(parameter)] for parameter in group["params"]
        }
        for group in optimizer.param_groups
    }

    assert groups_by_decay[0.1] == {"dense.weight"}
    assert groups_by_decay[0.0] == {
        "dense.bias",
        "LayerNorm.bias",
        "LayerNorm.weight",
    }


def test_partial_unfreeze_skips_integer_and_bool_tensors() -> None:
    torch = pytest.importorskip("torch")

    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])
            self.layers[0].register_parameter(
                "integer_weight",
                torch.nn.Parameter(
                    torch.tensor([1], dtype=torch.long),
                    requires_grad=False,
                ),
            )
            self.layers[0].register_parameter(
                "bool_weight",
                torch.nn.Parameter(
                    torch.tensor([True], dtype=torch.bool),
                    requires_grad=False,
                ),
            )

    class _Wrapper(PartialUnfreezeMixin):
        unfreeze_depth_level = "l"

        def __init__(self) -> None:
            self._model = _TinyModel()
            self._partial_head_keywords = ("layers.0",)

    wrapper = _Wrapper()
    wrapper._set_partial_trainable_layers()
    params = dict(wrapper._model.named_parameters())

    assert params["layers.0.weight"].requires_grad is True
    assert params["layers.0.bias"].requires_grad is True
    assert params["layers.0.integer_weight"].requires_grad is False
    assert params["layers.0.bool_weight"].requires_grad is False


def test_training_optimizer_supports_adafactor_with_matching_decay_split() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(3, 3)
            self.layer_norm = torch.nn.LayerNorm(3)

    model = _TinyModel()
    optimizer = training_optimizer(model, _train_config(optimizer="adafactor"))

    assert optimizer.__class__.__name__ == "Adafactor"
    assert len(optimizer.param_groups) == 2

    names_by_param_id = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    groups_by_decay = {
        float(group["weight_decay"]): {
            names_by_param_id[id(parameter)] for parameter in group["params"]
        }
        for group in optimizer.param_groups
    }

    assert groups_by_decay[0.1] == {"proj.weight"}
    assert groups_by_decay[0.0] == {
        "proj.bias",
        "layer_norm.bias",
        "layer_norm.weight",
    }


def test_training_scheduler_uses_warmup_aware_constant_schedule() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    scheduler = training_scheduler(
        optimizer,
        _train_config(lr_scheduler="constant", warmup_ratio=0.2),
        total_steps=9,
    )

    lrs = _scheduler_lrs(
        optimizer=optimizer,
        scheduler=scheduler,
        steps=3,
    )

    assert lrs == pytest.approx([0.5, 1.0, 1.0])


def test_training_scheduler_accepts_polynomial() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.SGD([parameter], lr=1.0)

    scheduler = training_scheduler(
        optimizer,
        _train_config(lr_scheduler="polynomial"),
        total_steps=4,
    )

    assert scheduler is not None
    assert isinstance(scheduler.get_last_lr(), list)
