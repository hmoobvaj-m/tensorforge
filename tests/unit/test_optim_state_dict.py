from typing import Any

import numpy as np
import pytest
from tensorforge import Tensor, nn, optim


@pytest.mark.parametrize(
    "kind,options",
    [
        (optim.SGD, {}),
        (optim.SGD, dict(momentum=0.7)),
        (optim.SGD, dict(momentum=0.8, nesterov=True)),
        (optim.Adam, dict(betas=(0.6, 0.8), eps=0.1)),
        (optim.AdamW, dict(betas=(0.7, 0.9), eps=0.2)),
    ],
)
def test_resume(kind: Any, options: dict[str, Any]) -> None:
    a = nn.Parameter(3.0)
    b = nn.Parameter([1.0, 2.0])

    opt = kind(
        [a, b],
        lr=0.03,
        weight_decay=0.1,
        **options,
    )

    assert opt.state_dict()["slots"] == [None, None]

    a.backward(Tensor(2.0))

    opt.step()

    saved = opt.state_dict()

    assert saved["slots"][1] is None

    x = nn.Parameter(a.numpy())
    y = nn.Parameter(b.numpy())

    resumed = kind([x, y], lr=1.0)

    graph = x * x

    x.backward(Tensor(7.0))

    resumed.load_state_dict(saved)

    assert x.grad is not None
    assert x.grad.item() == 7

    graph.backward()

    assert resumed.state_dict()["config"] == saved["config"]

    for slot in saved["slots"]:
        if isinstance(slot, np.ndarray):
            slot.fill(99)
        elif slot is not None:
            slot["first"].fill(99)
            slot["second"].fill(99)

    for g in (None, 0.0, -1.0, 2.5):
        for run in (opt, resumed):
            run.zero_grad()

            if g is not None:
                run.params[0].backward(Tensor(g))

            run.params[1].backward(Tensor([0.5, -1.0]))

            run.step()

        for p, q in zip(opt.params, resumed.params, strict=True):
            np.testing.assert_array_equal(
                p.numpy(),
                q.numpy(),
                strict=True,
            )


def test_names() -> None:
    a = nn.Parameter(1.0)
    b = nn.Parameter(1.0)

    names = [("a", a), ("b", b)]

    source = optim.Adam([a, b])

    saved = source.state_dict(named_parameters=names)

    source.load_state_dict(
        saved,
        named_parameters=reversed(names),
    )

    with pytest.raises(ValueError):
        optim.Adam([b, a]).load_state_dict(
            saved,
            named_parameters=names,
        )

    for bad in (
        names[:1],
        [("a", a), ("a", b)],
        [("a", a), ("b", a)],
    ):
        with pytest.raises(ValueError):
            source.state_dict(named_parameters=bad)


@pytest.mark.parametrize(
    "field,value",
    [
        ("version", True),
        ("version", 2),
        ("optimizer", "Adam"),
        ("config", {}),
        ("layout", []),
        ("layout", [(), ()]),
        ("slots", []),
        ("extra", 1),
    ],
)
def test_schema(field: str, value: Any) -> None:
    opt = optim.AdamW([nn.Parameter(1.0), nn.Parameter(2.0)])

    state = opt.state_dict()

    state[field] = value

    with pytest.raises(ValueError):
        opt.load_state_dict(state)


@pytest.mark.parametrize(
    "key,value",
    [
        ("step", True),
        ("step", 0),
        ("step", 2**63),
        ("first", np.array([1.0])),
        ("first", np.array(1, dtype=np.float32)),
        ("second", np.array(-1.0)),
        ("second", np.array(np.nan)),
    ],
)
def test_late_failure(key: str, value: Any) -> None:
    a = nn.Parameter(1.0)
    b = nn.Parameter(2.0)

    opt = optim.Adam([a, b])

    (a + b).backward()

    opt.step()

    state = opt.state_dict()

    state["config"]["lr"] = 0.5

    state["slots"][0]["first"].fill(100)

    state["slots"][1][key] = value

    with pytest.raises(ValueError):
        opt.load_state_dict(state)

    assert opt.lr == 0.001

    assert opt.state_dict()["slots"][0]["first"].item() == pytest.approx(0.1)


@pytest.mark.parametrize(
    "other",
    [
        nn.Parameter([1.0]),
        nn.Parameter(1.0, dtype=np.float32),
        nn.Parameter(1.0, requires_grad=False),
    ],
)
def test_layout(other: nn.Parameter) -> None:
    state = optim.Adam([nn.Parameter(1.0, dtype=np.float64)]).state_dict()

    with pytest.raises(ValueError):
        optim.Adam([other]).load_state_dict(state)


def test_sgd_validation() -> None:
    p = nn.Parameter(1.0)

    opt = optim.SGD(
        [p],
        lr=0.5,
        momentum=0.9,
    )

    p.backward(Tensor(2.0))

    opt.step()

    state = opt.state_dict()

    state["config"]["momentum"] = 0

    with pytest.raises(ValueError):
        opt.load_state_dict(state)

    state["config"]["momentum"] = 0.9
    state["config"]["lr"] = -1

    with pytest.raises(ValueError):
        opt.load_state_dict(state)

    assert opt.lr == 0.5
    assert opt.momentum == 0.9
