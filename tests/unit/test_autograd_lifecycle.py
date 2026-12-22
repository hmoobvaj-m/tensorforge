import asyncio
import gc
import weakref
from typing import Any, cast

import numpy as np
import pytest
import tensorforge as tf


def test_inference() -> None:
    x = tf.Tensor([[2.0]], requires_grad=True)

    with tf.no_grad():
        for y in (x + x, 2 - x, -x, x.T, x.flatten(), x.sum(), x @ x):
            assert not y.requires_grad and y.is_leaf

            with pytest.raises(RuntimeError):
                y.backward()

        assert tf.Tensor(1.0, requires_grad=True).requires_grad

    assert x.requires_grad and (x @ x).requires_grad


def test_nested_exception() -> None:
    assert tf.is_grad_enabled()

    with tf.no_grad():
        with pytest.raises(ValueError), tf.no_grad():
            raise ValueError

        assert not tf.is_grad_enabled()

    assert tf.is_grad_enabled()


def test_task_isolation() -> None:
    async def worker() -> None:
        with tf.no_grad():
            await asyncio.sleep(0)
            assert not tf.is_grad_enabled()

    async def main() -> None:
        task = asyncio.create_task(worker())

        await asyncio.sleep(0)

        assert tf.is_grad_enabled()

        await task

    asyncio.run(main())


def test_release_shared_path() -> None:
    x = tf.Tensor(3.0, requires_grad=True)

    z = x * x
    a, b = z + 1, z * 2

    a.backward()

    with tf.no_grad():
        b.backward(retain_graph=False)

    assert x.grad is not None and x.grad.item() == 18
    assert not z.is_leaf and z.detach().item() == 9

    for output in (a, b, z):
        with pytest.raises(RuntimeError, match="released"):
            output.backward()

    assert x.grad.item() == 18

    x.zero_grad()

    (x * x).backward(retain_graph=False)

    assert x.grad is not None and x.grad.item() == 6


def test_release_drops_parent() -> None:
    x = tf.Tensor(2.0, requires_grad=True)

    y = x * 2
    ref = weakref.ref(y)

    loss = y.sum()

    del y

    assert ref() is not None

    loss.backward(retain_graph=False)

    gc.collect()

    assert ref() is None


def test_failed_backward_can_retry() -> None:
    x = tf.Tensor(1.0, requires_grad=True)
    y = x * 2.0

    with pytest.raises(TypeError, match="retain_graph"):
        y.backward(retain_graph=cast(Any, 1))

    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        y.backward(
            tf.Tensor(np.finfo(np.float64).max),
            retain_graph=False,
        )

    assert x.grad is None

    y.backward(retain_graph=False)

    assert x.grad is not None and x.grad.item() == 2
