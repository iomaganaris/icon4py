# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import functools
import pathlib
import types
import typing
import warnings

import dace
import gt4py.next as gtx
import numpy as np
import pytest
from dace.transformation.passes import move_array_out_of_kernel
from gt4py.next.program_processors.runners.dace import transformations as gtx_transformations

from icon4py.model.common import (
    backend_configuration as backend_cfg,
    dimension,
    field_type_aliases as fa,
    model_backends,
    model_options,
)
from icon4py.model.common.model_options import customize_backend, setup_program


@pytest.fixture(autouse=True)
def clear_backend_workspace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ICON4PY_BACKEND_WORKSPACE_SIZE", raising=False)


@gtx.field_operator  # type: ignore[call-overload]
def field_op_return_field(field: fa.CellKField[float], factor: float) -> fa.CellKField[float]:
    return field + factor


@gtx.program  # type: ignore[call-overload]
def program_return_field(field: fa.CellKField[float], factor: float):  # type: ignore[no-untyped-def]
    field_op_return_field(field, factor, out=field)


@pytest.mark.parametrize(
    "backend_factory, expected_backend",
    [
        (
            model_backends.make_custom_gtfn_backend,
            model_backends.make_custom_gtfn_backend(device=model_backends.CPU),
        ),
        (
            model_backends.make_custom_dace_backend,
            model_backends.make_custom_dace_backend(device=model_backends.CPU),
        ),
    ],
)
def test_custom_backend_options(backend_factory: typing.Callable, expected_backend: str) -> None:
    backend_options: dict = {
        "backend_factory": backend_factory,
        "device": model_backends.CPU,
    }
    backend = customize_backend(None, backend_options)
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(expected_backend) == repr(backend)


def test_custom_backend_device() -> None:
    device = model_backends.CPU
    backend = customize_backend(None, device)
    default_backend = model_backends.make_custom_dace_backend(device=device)
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(default_backend) == repr(backend)


def test_custom_backend_with_external_workspace_config_and_no_explicit_device() -> None:
    backend = customize_backend(
        None,
        {"backend_factory": model_backends.make_custom_dace_backend, "device": None},
        backend_config=backend_cfg.BackendConfig(workspace_size=4096),
    )
    assert backend is not None
    assert hasattr(backend, "external_workspace")
    assert backend.external_workspace[gtx.DeviceType.CPU].size == 4096


@pytest.mark.parametrize(
    "backend",
    [
        model_backends.make_custom_dace_backend(device=model_backends.CPU),  # conrete backend
        model_backends.CPU,
        {"backend_factory": model_backends.make_custom_dace_backend, "device": model_backends.CPU},
        {"backend_factory": model_backends.make_custom_dace_backend},
        {"device": model_backends.CPU},
    ],
)
def test_setup_program_defaults(
    backend: model_backends.BackendLike,
) -> None:
    testee = setup_program(backend=backend, program=program_return_field)
    expected_backend = model_backends.make_custom_dace_backend(device=model_backends.CPU)
    expected_program = functools.partial(
        program_return_field.with_backend(expected_backend)
        .with_compilation_options(enable_jit=False)
        .compile(
            offset_provider={},
        ),
        offset_provider={},
    )
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(testee) == repr(expected_program)


@pytest.mark.parametrize(
    "backend_params, canonical_backend_params",
    [
        (model_backends.BACKENDS["embedded"], model_backends.BACKENDS["embedded"]),
        (
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.GPU,
            },
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.GPU,
            },
        ),
        (
            {"backend_factory": model_backends.make_custom_dace_backend},
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.CPU,
            },
        ),
        (
            {"device": model_backends.GPU},
            {
                "backend_factory": model_backends.make_custom_dace_backend,
                "device": model_backends.GPU,
            },
        ),
    ],
)
def test_setup_program_specify_inputs(
    backend_params: model_backends.BackendLike,
    canonical_backend_params: model_backends.BackendDescriptor | None,
) -> None:
    testee = setup_program(backend=backend_params, program=program_return_field)
    # Built through `customize_backend` so that the expected backend carries the same
    # device-specific default options (e.g. GPU block sizes) as the one under test.
    expected_backend = customize_backend(None, canonical_backend_params)
    if expected_backend is None:
        expected_program = functools.partial(
            program_return_field.with_backend(expected_backend), offset_provider={}
        )
    else:
        expected_program = functools.partial(
            program_return_field.with_backend(expected_backend)
            .with_compilation_options(enable_jit=False)
            .compile(
                offset_provider={},
            ),
            offset_provider={},
        )
    # TODO(havogt): test should be improved to work without string comparison
    assert repr(testee) == repr(expected_program)


@pytest.mark.parametrize(
    "program, expected",
    [
        (
            "compute_rho_theta_pgrad_and_update_vn",
            {
                "vertical_split_allow_shared_output": True,
                "vertical_split_shared_output_dimension": dimension.KDim,
            },
        ),
        (
            "vertically_implicit_solver_at_predictor_step",
            {"fuse_scan_inputs": True, "scan_fusion_scope": "field_operator"},
        ),
        (
            "vertically_implicit_solver_at_corrector_step",
            {"fuse_scan_inputs": True, "scan_fusion_scope": "field_operator"},
        ),
        ("another_program", {}),
    ],
)
def test_selected_fusion_options(program: str, expected: dict) -> None:
    descriptor = {"optimization_args": {"optimization_hooks": {}}}
    options = model_options.get_dace_options(program, None, **descriptor)["optimization_args"]
    assert all(options[key] == value for key, value in expected.items())
    assert "vertical_split_shared_output_data" not in options
    assert options.get("fuse_scan_inputs", False) == expected.get("fuse_scan_inputs", False)
    assert options.get("vertical_split_allow_shared_output", False) == expected.get(
        "vertical_split_allow_shared_output", False
    )
    assert descriptor == {"optimization_args": {"optimization_hooks": {}}}


@pytest.mark.parametrize(
    "program, flag",
    [
        ("compute_rho_theta_pgrad_and_update_vn", "vertical_split_allow_shared_output"),
        ("vertically_implicit_solver_at_predictor_step", "fuse_scan_inputs"),
        ("vertically_implicit_solver_at_corrector_step", "fuse_scan_inputs"),
    ],
)
def test_fusion_can_be_disabled(program: str, flag: str) -> None:
    options = model_options.get_dace_options(program, None, optimization_args={flag: False})
    assert options["optimization_args"][flag] is False


@pytest.mark.parametrize(
    "program, expected_hook",
    [
        (
            "compute_tracer_advection_after_horizontal_limiter",
            model_options._dace_replace_concat_where_copies,
        ),
        ("compute_vertical_tracer_flux", model_options._dace_replace_concat_where_copies),
        ("another_program", None),
    ],
)
def test_tracer_ppm_programs_replace_concat_where_copies(
    program: str, expected_hook: typing.Any
) -> None:
    options = model_options.get_dace_options(program, None)
    hooks = options.get("optimization_args", {}).get("optimization_hooks", {})
    assert hooks.get(gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowPost) is expected_hook
    # Before the map fusion the hook changes the fusion, and the rounding of the results.
    assert gtx_transformations.GT4PyAutoOptHook.TopLevelDataFlowPre not in hooks


@pytest.mark.parametrize(
    "program, device, expected_maxnreg",
    [
        pytest.param(
            "compute_tracer_advection_after_horizontal_limiter",
            model_backends.DeviceType.CUDA,
            64,
            id="after-horizontal-limiter-cuda",
        ),
        pytest.param(
            "compute_vertical_tracer_flux",
            model_backends.DeviceType.CUDA,
            64,
            id="vertical-flux-cuda",
        ),
        pytest.param(
            "compute_tracer_advection_after_horizontal_limiter",
            model_backends.DeviceType.ROCM,
            None,
            id="after-horizontal-limiter-rocm",
        ),
        pytest.param(
            "compute_vertical_tracer_flux",
            model_backends.DeviceType.ROCM,
            None,
            id="vertical-flux-rocm",
        ),
        pytest.param(
            "another_program",
            model_backends.DeviceType.CUDA,
            None,
            id="other-program-cuda",
        ),
    ],
)
def test_tracer_ppm_programs_limit_gpu_registers(
    program: str,
    device: model_backends.DeviceType,
    expected_maxnreg: int | None,
) -> None:
    options = model_options._program_specific_dace_options(program, device)
    assert options.get("optimization_args", {}).get("gpu_maxnreg") == expected_maxnreg


@pytest.mark.parametrize(
    "compute_capability, expected_block_size_2d, expected_blocking_size",
    [
        (None, (32, 8, 1), 0),
        ((7, 5), (32, 8, 1), 0),
        ((8, 0), (128, 1, 1), 16),
        ((9, 0), (32, 8, 1), 0),
    ],
)
def test_cuda_device_specific_options(
    monkeypatch: pytest.MonkeyPatch,
    compute_capability: tuple[int, int] | None,
    expected_block_size_2d: tuple[int, int, int],
    expected_blocking_size: int,
) -> None:
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: compute_capability)

    descriptor = {"device": model_backends.DeviceType.CUDA}
    optimization_args = model_options.get_dace_options("any_program", None, **descriptor)[
        "optimization_args"
    ]

    assert optimization_args["gpu_block_size_2d"] == expected_block_size_2d
    assert optimization_args["gpu_block_size_1d"] == (256, 1, 1)
    if expected_blocking_size:
        assert optimization_args["blocking_size"] == expected_blocking_size
        assert optimization_args["blocking_dims"] == list(dimension.vertical_dims())
        assert optimization_args["blocking_only_if_independent_nodes"] is False
    else:
        assert "blocking_size" not in optimization_args


@pytest.mark.parametrize("backend_config", [None, backend_cfg.BackendConfig(workspace_size=4096)])
def test_cuda_options_pool_arrays_moved_out_of_gpu_kernels(
    monkeypatch: pytest.MonkeyPatch, backend_config: backend_cfg.BackendConfig | None
) -> None:
    monkeypatch.setattr(model_options, "_cuda_compute_capability", lambda: (9, 0))

    options = model_options._device_specific_dace_options(
        model_backends.DeviceType.CUDA, backend_config
    )

    hooks = options["optimization_args"]["optimization_hooks"]
    assert (
        hooks[gtx_transformations.GT4PyAutoOptHook.AfterToGPU]
        is model_options._dace_pool_arrays_moved_out_of_gpu_kernels
    )


def test_rocm_options_do_not_pool_arrays_moved_out_of_gpu_kernels() -> None:
    options = model_options._device_specific_dace_options(
        model_backends.DeviceType.ROCM, backend_cfg.BackendConfig(workspace_size=4096)
    )

    hooks = options["optimization_args"].get("optimization_hooks", {})
    assert gtx_transformations.GT4PyAutoOptHook.AfterToGPU not in hooks


def test_pool_hook_marks_scoped_register_arrays_too_large_for_registers() -> None:
    sdfg = dace.SDFG("pool_moved_gpu_kernel_arrays")
    sdfg.add_transient("large_register", (100,), dace.float64, storage=dace.StorageType.Register)
    sdfg.add_transient("small_register", (3,), dace.float64, storage=dace.StorageType.Register)
    sdfg.add_transient(
        "persistent_register",
        (100,),
        dace.float64,
        storage=dace.StorageType.Register,
        lifetime=dace.AllocationLifetime.Persistent,
    )
    sdfg.add_transient(
        "global_transient", (100,), dace.float64, storage=dace.StorageType.GPU_Global
    )
    sdfg.add_array("global_input", (100,), dace.float64, storage=dace.StorageType.GPU_Global)
    inner = dace.SDFG("inner")
    inner.add_transient(
        "nested_large_register", (100,), dace.float64, storage=dace.StorageType.Register
    )
    inner.add_state("inner_state")
    sdfg.add_state("outer_state").add_nested_sdfg(inner, {}, {})

    model_options._dace_pool_arrays_moved_out_of_gpu_kernels(sdfg)

    assert sdfg.arrays["large_register"].pool is True
    assert inner.arrays["nested_large_register"].pool is True
    assert sdfg.arrays["small_register"].pool is False
    assert sdfg.arrays["persistent_register"].pool is False
    assert sdfg.arrays["global_transient"].pool is False
    assert sdfg.arrays["global_input"].pool is False


def test_array_moved_out_of_gpu_kernel_keeps_pool_flag() -> None:
    # The hook relies on DaCe's code generator keeping the flag when it moves the array.
    sdfg = dace.SDFG("kernel_with_column")
    sdfg.add_array("out", (10,), dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("column", (100,), dace.float64, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    map_entry, map_exit = state.add_map(
        "kernel", {"i": "0:10"}, schedule=dace.ScheduleType.GPU_Device
    )
    write = state.add_tasklet("write", {}, {"value"}, "value = 1.0")
    read = state.add_tasklet("read", {"value"}, {"result"}, "result = value")
    column = state.add_access("column")
    state.add_nedge(map_entry, write, dace.Memlet())
    state.add_edge(write, "value", column, None, dace.Memlet("column[0]"))
    state.add_edge(column, None, read, "value", dace.Memlet("column[0]"))
    state.add_memlet_path(
        read, map_exit, state.add_access("out"), src_conn="result", memlet=dace.Memlet("out[i]")
    )

    model_options._dace_pool_arrays_moved_out_of_gpu_kernels(sdfg)
    move_array_out_of_kernel.MoveArrayOutOfKernel().apply_pass(sdfg, {})

    moved = sdfg.arrays["column"]
    assert moved.storage == dace.StorageType.GPU_Global
    assert moved.pool is True


def _read_concat(state: dace.SDFGState, concat: dace.nodes.AccessNode, out: str) -> None:
    """Add a map that reads 'concat' pointwise and writes twice the value into 'out'."""
    sdfg = state.sdfg
    n, k = sdfg.arrays[concat.data].shape
    sdfg.add_array(out, (n, k), dace.float64)
    state.add_mapped_tasklet(
        f"read_into_{out}",
        map_ranges={"i": f"0:{n}", "j": f"0:{k}"},
        inputs={"value": dace.Memlet(data=concat.data, subset="i, j")},
        code="result = 2.0 * value",
        outputs={"result": dace.Memlet(data=out, subset="i, j")},
        input_nodes={concat.data: concat},
        external_edges=True,
    )


def _concat_where_sdfg() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.AccessNode]:
    """The pattern of the PPM flux: 'concat' is 'a' shifted by a level, and 0 on the last."""
    sdfg = dace.SDFG("concat_where")
    sdfg.add_array("a", (5, 4), dace.float64)
    sdfg.add_transient("concat", (5, 4), dace.float64)
    state = sdfg.add_state()
    concat = state.add_access("concat")
    # The field branch, a copy.
    state.add_nedge(
        state.add_access("a"),
        concat,
        dace.Memlet(data="a", subset="0:5, 1:4", other_subset="0:5, 0:3"),
    )
    # The scalar branch, a map that writes into the result directly.
    state.add_mapped_tasklet(
        "write_zero",
        map_ranges={"i": "0:5"},
        inputs={},
        code="value = 0.0",
        outputs={"value": dace.Memlet(data="concat", subset="i, 3")},
        output_nodes={"concat": concat},
        external_edges=True,
    )
    return sdfg, state, concat


def test_concat_where_copy_is_replaced_when_a_map_writes_the_other_branch(
    tmp_path: pathlib.Path,
) -> None:
    sdfg, state, concat = _concat_where_sdfg()
    _read_concat(state, concat, "out")
    sdfg.validate()

    model_options._dace_replace_concat_where_copies(sdfg)

    sdfg.validate()
    assert "concat" not in sdfg.arrays
    assert not any(
        isinstance(edge.src, dace.nodes.AccessNode) and isinstance(edge.dst, dace.nodes.AccessNode)
        for edge in state.edges()
        if edge.data.data == "a"
    )
    sdfg.build_folder = str(tmp_path)
    a = np.random.default_rng(0).random((5, 4))
    out = np.zeros((5, 4))
    sdfg(a=a, out=out)
    np.testing.assert_array_equal(out[:, :3], 2 * a[:, 1:])
    np.testing.assert_array_equal(out[:, 3], 0)


def test_concat_where_transient_used_twice_is_not_buffered() -> None:
    sdfg, state, concat = _concat_where_sdfg()
    _read_concat(state, concat, "out")
    second_state = sdfg.add_state_after(state)
    _read_concat(second_state, second_state.add_access("concat"), "out2")
    sdfg.validate()
    arrays_before = set(sdfg.arrays)

    model_options._dace_replace_concat_where_copies(sdfg)

    sdfg.validate()
    assert set(sdfg.arrays) == arrays_before


def test_concat_where_transient_with_unsupported_consumer_is_restored() -> None:
    # GT4Py's replacement only handles consumers that read single elements.
    sdfg, state, concat = _concat_where_sdfg()
    sdfg.add_array("out", (5, 4), dace.float64)
    state.add_nedge(concat, state.add_access("out"), dace.Memlet(data="concat", subset="0:5, 0:4"))
    sdfg.validate()
    arrays_before = set(sdfg.arrays)

    model_options._dace_replace_concat_where_copies(sdfg)

    sdfg.validate()
    assert set(sdfg.arrays) == arrays_before
    assert {type(edge.src) for edge in state.in_edges(concat)} == {
        dace.nodes.AccessNode,
        dace.nodes.MapExit,
    }


def _program_named(name: str) -> typing.Any:
    # 'customize_backend' only needs the program name to select its options.
    return types.SimpleNamespace(__name__=name)


@pytest.mark.parametrize(
    "program_name, expected",
    [
        (
            "compute_rho_theta_pgrad_and_update_vn",
            {"vertical_split_allow_shared_output": True},
        ),
        ("vertically_implicit_solver_at_predictor_step", {"fuse_scan_inputs": True}),
        ("graupel_run", {"fuse_tasklets": True}),
    ],
)
def test_program_specific_options_from_backend_descriptor(
    program_name: str, expected: dict
) -> None:
    # The `backend` fixture and the driver hand the components the descriptor,
    # which `setup_program` customizes per program.
    descriptor = model_backends.BACKENDS["dace_cpu"]
    backend = customize_backend(_program_named(program_name), descriptor)
    options = backend.executor.translation.step.auto_optimize_args
    assert all(options[key] == value for key, value in expected.items())
    assert descriptor == model_backends.BACKENDS["dace_cpu"]


def test_program_specific_options_dropped_on_generic_backend_warn() -> None:
    generic = customize_backend(None, model_backends.BACKENDS["dace_cpu"])
    with pytest.warns(UserWarning, match="compute_rho_theta_pgrad_and_update_vn"):
        backend = customize_backend(
            _program_named("compute_rho_theta_pgrad_and_update_vn"), generic
        )
    assert backend is generic


def test_generic_backend_without_program_specific_options_does_not_warn() -> None:
    generic = customize_backend(None, model_backends.BACKENDS["dace_cpu"])
    gtfn = customize_backend(None, model_backends.BACKENDS["gtfn_cpu"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        customize_backend(program_return_field, generic)
        customize_backend(_program_named("compute_rho_theta_pgrad_and_update_vn"), gtfn)
        customize_backend(_program_named("compute_rho_theta_pgrad_and_update_vn"), None)


def test_backend_config_carried_by_descriptor() -> None:
    descriptor = model_options.with_backend_config(
        model_backends.CPU, backend_cfg.BackendConfig(workspace_size=4096)
    )
    assert model_backends.is_backend_descriptor(descriptor)
    backend = customize_backend(_program_named("any_program"), descriptor)
    assert backend.external_workspace[gtx.DeviceType.CPU].size == 4096
    assert "backend_config" in descriptor


def test_with_backend_config_keeps_concrete_backend() -> None:
    generic = customize_backend(None, model_backends.BACKENDS["dace_cpu"])
    assert model_options.with_backend_config(generic, None) is generic
    assert model_options.with_backend_config(None, None) is None


def test_bind_backend() -> None:
    bound = model_options.bind_backend(program_return_field, model_backends.BACKENDS["dace_cpu"])
    assert bound.backend is not None
    assert bound.backend.name == customize_backend(None, model_backends.BACKENDS["dace_cpu"]).name
    assert model_options.bind_backend(program_return_field, None).backend is None


def test_with_backend_config_none_keeps_descriptor_config() -> None:
    config = backend_cfg.BackendConfig(workspace_size=4096)
    descriptor = model_options.with_backend_config(model_backends.CPU, config)
    # e.g. the driver merging a 'driver.backend_config' that is not set
    assert model_options.with_backend_config(descriptor, None) is descriptor
    assert model_options.with_backend_config(model_backends.CPU, None) is model_backends.CPU
