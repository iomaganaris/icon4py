# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import mpi_decomposition


def _edge_k_field() -> gtx.Field:
    return gtx.as_field((dims.EdgeDim, dims.KDim), np.zeros((10, 100)))


def _edge_khalf_field() -> gtx.Field:
    return gtx.as_field((dims.EdgeDim, dims.KHalfDim), np.zeros((10, 101)))


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            (dims.EdgeDim, (np.zeros((10, 100)), np.zeros((10, 100)))),
            (dims.EdgeDim, (np.ones((10, 100)), np.ones((10, 100)))),
        ),
        (
            (dims.CellDim, (np.zeros((10, 100)),)),
            (dims.CellDim, (np.zeros((12, 100)),)),
        ),
        (
            (dims.CellDim, (np.zeros(10),)),
            (dims.CellDim, (np.zeros(12),)),
        ),
        (
            (dims.EdgeDim, (_edge_k_field(),)),
            (dims.EdgeDim, (_edge_k_field().ndarray,)),
        ),
    ],
    ids=["same_arrays_other_values", "other_horizontal_extent", "1d", "field_and_its_ndarray"],
)
def test_same_layout(first: tuple, second: tuple) -> None:
    get_layout = mpi_decomposition._get_exchange_layout
    assert get_layout(*first) == get_layout(*second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            (dims.EdgeDim, (np.zeros((10, 100)),)),
            (dims.EdgeDim, (np.zeros((10, 100)), np.zeros((10, 100)))),
        ),
        (
            (dims.EdgeDim, (_edge_k_field(),)),
            (dims.EdgeDim, (_edge_khalf_field(),)),
        ),
        (
            (dims.EdgeDim, (_edge_k_field(), _edge_khalf_field())),
            (dims.EdgeDim, (_edge_khalf_field(), _edge_k_field())),
        ),
        (
            (dims.CellDim, (np.zeros((10, 100), dtype=np.float64),)),
            (dims.CellDim, (np.zeros((10, 100), dtype=np.float32),)),
        ),
        (
            (dims.CellDim, (np.zeros((10, 100)),)),
            (dims.EdgeDim, (np.zeros((10, 100)),)),
        ),
    ],
    ids=["field_count", "levels", "field_order", "dtype", "dimension"],
)
def test_other_layout(first: tuple, second: tuple) -> None:
    get_layout = mpi_decomposition._get_exchange_layout
    assert get_layout(*first) != get_layout(*second)
