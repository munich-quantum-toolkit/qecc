# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the Routing."""

from __future__ import annotations

import importlib
import logging
import pickle  # ruff:ignore[suspicious-pickle-import]
import random
from typing import TYPE_CHECKING, cast

import pytest

import mqt.qecc.cococo.utils_routing as utils
from mqt.qecc.cococo import circuit_construction, layouts

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest_mock

    from mqt.qecc.cococo.types import Layout, pos


def test_basicrouter():
    """Test the BasicRouter class. By running some instance with testing==True."""
    layout_type = "triple"
    m = 2
    n = 2
    factories: list[pos] = [(22, 2), (5, -2), (10, -2), (9, 4), (17, -2)]
    remove_edges = False
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)
    layout = dict(enumerate(data_qubit_locs))
    t = 4

    q = len(data_qubit_locs)
    # j = 8
    num_gates = q * 2
    pairs = circuit_construction.generate_random_circuit(q, num_gates, tgate=True, ratio=0.8)  # circuit with t gates

    terminal_pairs = layouts.translate_layout_circuit(
        pairs, cast("dict[int|str,pos|list[pos]]", layout)
    )  # let's stick to the simple layout

    router = utils.BasicRouter(
        g,
        data_qubit_locs,
        factories,
        valid_path="cc",
        t=t,
        metric="exact",
        use_dag=True,
    )
    layers = router.split_layer_terminal_pairs(terminal_pairs)
    try:
        router.find_total_vdp_layers_dyn(layers, data_qubit_locs, router.factory_times, layout, testing=True)
    except Exception as exc:
        msg = "Something is wrong with the BasicRouter."
        raise ValueError(msg) from exc


def test_basicrouter_2():
    """Test the BasicRouter class without dag structure but naive layering. By running some instance with testing==True."""
    layout_type = "triple"
    m = 2
    n = 2
    factories: list[pos] = [(22, 2), (5, -2), (10, -2), (9, 4), (17, -2)]
    remove_edges = False
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)
    layout = dict(enumerate(data_qubit_locs))
    t = 4

    q = len(data_qubit_locs)
    # j = 8
    num_gates = q * 2
    pairs = circuit_construction.generate_random_circuit(q, num_gates, tgate=True, ratio=0.8)  # circuit with t gates

    terminal_pairs = layouts.translate_layout_circuit(
        pairs, cast("dict[int|str,pos|list[pos]]", layout)
    )  # let's stick to the simple layout

    router = utils.BasicRouter(
        g,
        data_qubit_locs,
        factories,
        valid_path="cc",
        t=t,
        metric="exact",
        use_dag=False,
    )
    layers = router.split_layer_terminal_pairs(terminal_pairs)
    try:
        router.find_total_vdp_layers_dyn(layers, data_qubit_locs, router.factory_times, layout, testing=True)
    except Exception as e:
        msg = "Something is wrong with the BasicRouter."
        raise ValueError(msg) from e


def test_basicrouter_3_sc_validpath():
    """Even though not used here, the SC variant of the valid path is tested."""
    layout_type = "triple"
    m = 2
    n = 2
    factories: list[pos] = [(22, 2), (5, -2), (10, -2), (9, 4), (17, -2)]
    remove_edges = False
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)
    layout = dict(enumerate(data_qubit_locs))
    t = 4

    q = len(data_qubit_locs)
    num_gates = q * 2
    pairs = circuit_construction.generate_random_circuit(q, num_gates, tgate=False, ratio=1.0)  # circuit with t gates

    terminal_pairs = layouts.translate_layout_circuit(
        pairs, cast("dict[int|str,pos|list[pos]]", layout)
    )  # let's stick to the simple layout

    router = utils.BasicRouter(
        g,
        data_qubit_locs,
        factories,
        valid_path="sc",
        t=t,
        metric="exact",
        use_dag=True,
    )
    layers = router.split_layer_terminal_pairs(terminal_pairs)
    try:
        router.find_total_vdp_layers_dyn(layers, data_qubit_locs, router.factory_times, layout, testing=True)
    except Exception as e:
        msg = "Something is wrong with the BasicRouter."
        raise ValueError(msg) from e


def test_teleportationrouter():
    """Test the TeleportationRouter class. By running some instance with testing==True."""
    layout_type = "triple"
    m = 2
    n = 2
    factories: list[pos] = [(22, 2), (5, -2), (10, -2), (9, 4), (17, -2)]
    remove_edges = False
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)
    layout = dict(enumerate(data_qubit_locs))
    t = 4

    q = len(data_qubit_locs)
    # j = 8
    num_gates = int(q * 2.4)
    pairs = circuit_construction.generate_random_circuit(q, num_gates, tgate=True, ratio=0.8)  # circuit with t gates

    terminal_pairs = layouts.translate_layout_circuit(pairs, cast("Layout", layout))  # let's stick to the simple layout

    router = utils.TeleportationRouter(
        g, data_qubit_locs, factories, valid_path="cc", t=t, metric="exact", use_dag=True, seed=7
    )

    max_iters = 2  # enough to hit all relevant code paths; larger values only lengthen the test
    T_start = 100.0  # ruff:ignore[non-lowercase-variable-in-function]
    T_end = 0.1  # ruff:ignore[non-lowercase-variable-in-function]
    alpha = 0.95
    t = 4  # mock value for cnot circuit
    radius = 10
    k_lookahead = 5

    steiner_init_type = "full_random"
    jump_harvesting = True

    reduce_steiner = True
    idle_move_type = "later"

    try:
        router.optimize_layers(
            terminal_pairs,
            layout,
            max_iters,
            T_start,
            T_end,
            alpha,
            radius=radius,
            k_lookahead=k_lookahead,
            steiner_init_type=steiner_init_type,
            jump_harvesting=jump_harvesting,
            reduce_steiner=reduce_steiner,
            idle_move_type=idle_move_type,
            reduce_init_steiner=False,
            stimtest=True,
        )
    except Exception as e:
        msg = "Something is wrong with the TeleportationRouter class."
        raise ValueError(msg) from e

    # also run with reduce_init_steiner=True and other steiner init type --> increase coverage
    router = utils.TeleportationRouter(
        g, data_qubit_locs, factories, valid_path="cc", t=t, metric="exact", use_dag=True, seed=1
    )
    try:
        router.optimize_layers(
            terminal_pairs,
            layout,
            max_iters,
            T_start,
            T_end,
            alpha,
            radius=radius,
            k_lookahead=k_lookahead,
            steiner_init_type="on_path_random",
            jump_harvesting=jump_harvesting,
            reduce_steiner=reduce_steiner,
            idle_move_type=idle_move_type,
            reduce_init_steiner=True,
            stimtest=True,
        )
    except Exception as e:
        msg = "Something is wrong with the TeleportationRouter class (on path_random, reduce init steiner true)."
        raise ValueError(msg) from e


@pytest.mark.parametrize("save_schedule", [False, True])
def test_teleportationrouter_schedule_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_schedule: bool
) -> None:
    """Test that optimize_layers writes the schedule only to the file given as schedule_path."""
    monkeypatch.chdir(tmp_path)
    factories: list[pos] = [(22, 2), (5, -2), (10, -2), (9, 4), (17, -2)]
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable("triple", 2, 2, factories, False)
    layout = dict(enumerate(data_qubit_locs))
    pairs = circuit_construction.generate_random_circuit(len(data_qubit_locs), 9, tgate=True, ratio=0.8)
    terminal_pairs = layouts.translate_layout_circuit(pairs, cast("Layout", layout))
    router = utils.TeleportationRouter(
        g, data_qubit_locs, factories, valid_path="cc", t=4, metric="exact", use_dag=True, seed=7
    )
    schedule_path = tmp_path / "schedule.pkl" if save_schedule else None

    schedule, _ = router.optimize_layers(
        terminal_pairs,
        layout,
        max_iters=2,
        T_start=100.0,
        T_end=0.1,
        alpha=0.95,
        radius=10,
        k_lookahead=5,
        steiner_init_type="full_random",
        jump_harvesting=True,
        reduce_steiner=True,
        idle_move_type="later",
        schedule_path=schedule_path,
    )

    if schedule_path is None:
        assert not list(tmp_path.iterdir())
    else:
        assert list(tmp_path.iterdir()) == [schedule_path]
        with schedule_path.open("rb") as f:
            assert pickle.load(f) == schedule  # ruff:ignore[suspicious-pickle-usage]


def test_count_crossings():
    """Count the crossings in the BasicRouter class."""
    layout_type = "triple"
    m = 3
    n = 4
    factories: list[pos] = []
    remove_edges = False
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)

    # adapt data_qubit_locs such that we provocate a locking
    data_qubit_locs.append((8, 5))
    data_qubit_locs.append((2, 3))

    t = 4

    len(data_qubit_locs)

    router = utils.BasicRouter(
        g,
        data_qubit_locs,
        factories,
        valid_path="cc",
        t=t,
        metric="exact",
        use_dag=True,
    )

    terminal_pairs_1 = [((8, 4), (5, 0)), ((8, 4), (36, 0)), ((2, 2), (13, 4))]
    layers_1 = cast("list[list[tuple[pos, pos]]]", router.split_layer_terminal_pairs(terminal_pairs_1))

    num_crossings = router.count_crossings(layers_1, data_qubit_locs)
    assert num_crossings == 600, "count_crossings does not work as expected."

    terminal_pairs_2 = [((0, 0), (8, 5)), ((2, 4), (7, 0))]
    layers_2 = router.split_layer_terminal_pairs(terminal_pairs_2)

    crossings_lst = router.count_crossings_per_layer(layers_2, t_crossings=False)
    assert sum(crossings_lst) == 2, "count_crossings_per_layer is wrong."

    # with t
    factories = [(-1, -2)]
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable(layout_type, m, n, factories, remove_edges)
    router = utils.BasicRouter(
        g,
        data_qubit_locs,
        factories,
        valid_path="cc",
        t=t,
        metric="exact",
        use_dag=True,
    )

    terminal_pairs_3 = [((0, 0), (8, 5)), ((2, 4), (7, 0)), (2, 2)]
    layers_3 = router.split_layer_terminal_pairs(terminal_pairs_3)

    crossings_lst = router.count_crossings_per_layer(layers_3, t_crossings=True)
    assert sum(crossings_lst) == 4, "count_crossings_per_layer is wrong."


def _small_router_setup(
    seed: int = 7, metric: str = "exact", num_gates: int = 9
) -> tuple[utils.TeleportationRouter, Sequence[pos | tuple[pos, pos]], dict[int, pos]]:
    """Return a TeleportationRouter, a circuit with T gates and the layout for a small triple layout."""
    factories: list[pos] = [(22, 2), (5, -2), (10, -2), (9, 4), (17, -2)]
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable("triple", 2, 2, factories, False)
    layout = dict(enumerate(data_qubit_locs))
    pairs = circuit_construction.generate_random_circuit(len(data_qubit_locs), num_gates, tgate=True, ratio=0.8, seed=3)
    terminal_pairs = layouts.translate_layout_circuit(pairs, cast("Layout", layout))
    router = utils.TeleportationRouter(
        g, data_qubit_locs, factories, valid_path="cc", t=4, metric=metric, use_dag=True, seed=seed
    )
    return router, terminal_pairs, layout


def _optimize(
    router: utils.TeleportationRouter,
    terminal_pairs: Sequence[pos | tuple[pos, pos]],
    layout: dict[int, pos],
    stimtest: bool = False,
    max_iters: int = 5,
) -> list[dict[str, object]]:
    """Run optimize_layers with small settings and return the schedule."""
    schedule, _ = router.optimize_layers(
        terminal_pairs,
        layout,
        max_iters=max_iters,
        T_start=100.0,
        T_end=0.1,
        alpha=0.95,
        radius=10,
        k_lookahead=5,
        steiner_init_type="full_random",
        jump_harvesting=True,
        reduce_steiner=True,
        idle_move_type="later",
        stimtest=stimtest,
    )
    return cast("list[dict[str, object]]", schedule)


def test_teleportationrouter_rejects_crossing_metric() -> None:
    """The crossing metric is not finished for the TeleportationRouter."""
    with pytest.raises(ValueError, match="metric='exact'"):
        _small_router_setup(metric="crossing")


def test_teleportationrouter_depends_only_on_its_seed() -> None:
    """The schedule depends on the seed of the router and not on the global random state."""
    # This circuit and number of iterations are large enough that the random choices change the schedule.
    schedules = []
    for global_seed in range(3):
        router, terminal_pairs, layout = _small_router_setup(seed=3, num_gates=20)
        random.seed(global_seed)
        schedules.append(_optimize(router, terminal_pairs, layout, max_iters=20))
    assert schedules[1] == schedules[0]
    assert schedules[2] == schedules[0]

    router, terminal_pairs, layout = _small_router_setup(seed=4, num_gates=20)
    assert _optimize(router, terminal_pairs, layout, max_iters=20) != schedules[0]


def test_teleportationrouter_keeps_global_random_state() -> None:
    """Building and running the router does not change the state of the global random module."""
    random.seed(123)
    state = random.getstate()
    router, terminal_pairs, layout = _small_router_setup()
    _optimize(router, terminal_pairs, layout)
    assert random.getstate() == state


def test_optimize_layers_runs_once_per_router() -> None:
    """A second call on the same router raises, because the first call moved the qubits of the router."""
    router, terminal_pairs, layout = _small_router_setup()
    _optimize(router, terminal_pairs, layout)
    with pytest.raises(RuntimeError, match="already called"):
        _optimize(router, terminal_pairs, layout)


def test_optimize_layers_raises_for_wrong_gate_count(mocker: pytest_mock.MockerFixture) -> None:
    """A schedule with the wrong number of gates is an error, not a warning."""
    mocker.patch.object(utils.tst, "check_num_gates", return_value=False)
    router, terminal_pairs, layout = _small_router_setup()
    with pytest.raises(utils.RoutingError, match="number of"):
        _optimize(router, terminal_pairs, layout)


def test_optimize_layers_raises_for_failed_stim_test(mocker: pytest_mock.MockerFixture) -> None:
    """A schedule that fails the stim test is an error, not a warning."""
    mocker.patch.object(utils.tst, "check_order_dyn_gates", return_value=False)
    router, terminal_pairs, layout = _small_router_setup()
    with pytest.raises(utils.RoutingError, match="Stim test failed"):
        _optimize(router, terminal_pairs, layout, stimtest=True)


def test_optimize_layers_raises_when_routing_is_stuck(mocker: pytest_mock.MockerFixture) -> None:
    """If no gate can be routed for more than t layers, the router raises instead of returning a partial schedule."""
    router, terminal_pairs, layout = _small_router_setup()

    def route_nothing(
        layer: Sequence[pos | tuple[pos, pos]], logical_pos: list[pos] | None, factory_times: dict[pos, int]
    ) -> tuple[dict[object, object], list[pos | tuple[pos, pos]], dict[pos, int]]:
        del logical_pos
        return {}, list(layer), factory_times

    mocker.patch.object(router, "find_max_vdp_set", side_effect=route_nothing)
    with pytest.raises(utils.RoutingError, match="could not route anything"):
        _optimize(router, terminal_pairs, layout)


def test_import_configures_no_logging() -> None:
    """Importing cococo adds no log handler and sets no log level, so the application controls the logging."""
    module_logger = logging.getLogger(utils.__name__)
    module_logger.handlers.clear()
    module_logger.setLevel(logging.NOTSET)
    importlib.reload(utils)
    assert module_logger.handlers == []
    assert module_logger.level == logging.NOTSET


def test_factory_waits_do_not_count_as_stuck_routing() -> None:
    """Waiting for a factory between T gates is progress, not a locked qubit."""
    factories: list[pos] = [(22, 2)]
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable("triple", 2, 2, factories, False)
    layout = dict(enumerate(data_qubit_locs))
    pairs: list[tuple[int, int] | int] = [(0, 1), 0, 0, 0, (1, 2)]
    terminal_pairs = layouts.translate_layout_circuit(pairs, cast("Layout", layout))
    router = utils.TeleportationRouter(
        g, data_qubit_locs, factories, valid_path="cc", t=4, metric="exact", use_dag=False, seed=1
    )
    schedule = _optimize(router, terminal_pairs, layout, stimtest=True, max_iters=0)
    assert schedule
