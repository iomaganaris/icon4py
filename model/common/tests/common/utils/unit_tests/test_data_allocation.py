# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing
import numpy as np
import pytest

from icon4py.model.common import dimension as dims
from icon4py.model.common.utils import data_allocation
from icon4py.model.testing.fixtures import backend, backend_allocator


_CELL_K_DOMAIN = gtx.domain({dims.CellDim: 101, dims.KDim: 7})


def _array_cases() -> list:
    rng = np.random.default_rng(0)
    return [
        pytest.param(np.array(rng.normal(size=(7, 5)), order="C"), id="c_order"),
        pytest.param(np.array(rng.normal(size=(7, 5)), order="F"), id="f_order"),
        pytest.param(
            np.array(rng.normal(size=(104, 7)), order="F")[:101, :],
            id="padded_horizontal_first",
        ),
        pytest.param(
            np.transpose(rng.normal(size=(4, 5, 6)), axes=(1, 2, 0)),
            id="permuted_3d",
        ),
        pytest.param(rng.normal(size=(9,)), id="1d"),
        pytest.param(np.asarray(rng.normal()), id="0d"),
    ]


@pytest.mark.parametrize("array", _array_cases())
def test_fill_matches_plain_assignment(array: np.ndarray) -> None:
    expected = array.copy()
    expected[...] = 3.5

    data_allocation.fill(array, 3.5)

    assert np.array_equal(array, expected)


@pytest.mark.parametrize("array", _array_cases())
def test_add_in_place_matches_plain_addition(array: np.ndarray) -> None:
    addend = np.asarray(np.random.default_rng(1).normal(size=array.shape))
    expected = array.copy()
    expected[...] += addend

    data_allocation.add_in_place(array, addend)

    assert np.array_equal(array, expected)


def test_add_in_place_with_addend_of_another_layout_matches_plain_addition() -> None:
    rng = np.random.default_rng(2)
    target = np.array(rng.normal(size=(6, 4)), order="F")
    addend = np.array(rng.normal(size=(6, 4)), order="C")
    expected = target.copy()
    expected[...] += addend

    data_allocation.add_in_place(target, addend)

    assert np.array_equal(target, expected)


def test_memory_order_of_gt4py_field_puts_horizontal_axis_last(
    backend_allocator: gtx_typing.Allocator,
) -> None:
    # The reason for 'fill' and 'add_in_place': GT4Py's fields are horizontal-first.
    field = gtx.zeros(_CELL_K_DOMAIN, dtype=float, allocator=backend_allocator)

    assert data_allocation._axes_in_memory_order(field.ndarray) == (1, 0)


def test_fill_on_gt4py_field(backend_allocator: gtx_typing.Allocator) -> None:
    field = gtx.zeros(_CELL_K_DOMAIN, dtype=float, allocator=backend_allocator)

    data_allocation.fill(field.ndarray, 2.0)

    assert np.array_equal(field.asnumpy(), np.full(field.shape, 2.0))


def test_add_in_place_on_gt4py_field(backend_allocator: gtx_typing.Allocator) -> None:
    rng = np.random.default_rng(3)
    target_values = rng.normal(size=_CELL_K_DOMAIN.shape)
    addend_values = rng.normal(size=_CELL_K_DOMAIN.shape)
    target = gtx.zeros(_CELL_K_DOMAIN, dtype=float, allocator=backend_allocator)
    addend = gtx.zeros(_CELL_K_DOMAIN, dtype=float, allocator=backend_allocator)
    xp = data_allocation.array_namespace(target.ndarray)
    target.ndarray[...] = xp.asarray(target_values)
    addend.ndarray[...] = xp.asarray(addend_values)

    data_allocation.add_in_place(target.ndarray, addend.ndarray)

    assert np.array_equal(target.asnumpy(), target_values + addend_values)
