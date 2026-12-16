# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Test the Routing."""

from __future__ import annotations

import pickle  # ruff:ignore[suspicious-pickle-import]
import random
from typing import TYPE_CHECKING, cast

import pytest

import mqt.qecc.cococo.utils_routing as utils
from mqt.qecc.cococo import circuit_construction, layouts
from mqt.qecc.cococo import internal_testing as tst
from mqt.qecc.cococo.types import RouteInfo

if TYPE_CHECKING:
    from pathlib import Path

    import networkx as nx

    from mqt.qecc.cococo.types import Gate, Layout, pos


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


# ------------------ fine-grained routing ------------------


def _line(start: pos, end: pos) -> list[pos]:
    """Return the straight horizontal or vertical path from `start` to `end`, both included."""
    (x0, y0), (x1, y1) = start, end
    if y0 == y1:
        step = 1 if x1 >= x0 else -1
        return [(x, y0) for x in range(x0, x1 + step, step)]
    step = 1 if y1 >= y0 else -1
    return [(x0, y) for y in range(y0, y1 + step, step)]


def test_check_phase_disjoint_fg():
    """The two-phase check fails if two routes use one node in the same phase."""
    path_a = _line((0, 2), (4, 2))
    path_b = _line((2, 0), (2, 4))
    route_a = RouteInfo(gate=(path_a[0], path_a[-1]), path=tuple(path_a), ancilla_idx=3, first_part="control")
    route_b = RouteInfo(gate=(path_b[0], path_b[-1]), path=tuple(path_b), ancilla_idx=3, first_part="control")
    with pytest.raises(ValueError, match="duplicated"):
        tst.check_phase_disjoint_fg({0: {route_a.gate: route_a, route_b.gate: route_b}})
    route_b.first_part = "target"
    assert tst.check_phase_disjoint_fg({0: {route_a.gate: route_a, route_b.gate: route_b}})


def _cnot_instance(num_gates_factor: float) -> tuple[nx.Graph, list[pos], dict[int, pos], list[Gate]]:
    """Return graph, data qubit positions, layout, and a CNOT circuit on a small triple layout."""
    g, data_qubit_locs, _factory_ring = layouts.gen_layout_scalable("triple", 2, 2, [], False)
    layout = dict(enumerate(data_qubit_locs))
    q = len(data_qubit_locs)
    pairs = circuit_construction.generate_random_circuit(q, int(q * num_gates_factor), tgate=False)
    terminal_pairs = layouts.translate_layout_circuit(pairs, cast("Layout", layout))
    return g, data_qubit_locs, layout, list(terminal_pairs)


def _assert_valid_fine_layer(routes: dict[Gate, RouteInfo]) -> None:
    """Check that every T-junction window contains the ancilla, stays inside the path, and is used by no other path."""
    for gate, route_info in routes.items():
        assert route_info.junction_lo is not None
        assert route_info.junction_hi is not None
        assert 1 <= route_info.junction_lo <= route_info.ancilla_idx <= route_info.junction_hi
        assert route_info.junction_hi <= len(route_info.path) - 2
        other_nodes = {node for other, ri in routes.items() if other != gate for node in ri.path}
        assert route_info.ancilla not in other_nodes
        assert not other_nodes & set(route_info.path[route_info.junction_lo : route_info.junction_hi + 1])


def test_fine_grained_routing():
    """Fine-grained routing routes every CNOT in a valid order with two-phase disjoint layers."""
    random.seed(7)  # BasicRouter picks ancilla positions with the global random module
    g, data_qubit_locs, layout, terminal_pairs = _cnot_instance(3)
    router = utils.BasicRouter(g, data_qubit_locs, [], valid_path="cc", t=4, metric="exact", use_dag=True)
    layers = router.split_layer_terminal_pairs(terminal_pairs)

    fg_layers, _ = router.find_total_fine_grained_vdp_dyn(
        layers, data_qubit_locs, router.factory_times, max_overlap=5, layout=layout, testing=True
    )

    assert fg_layers is not None
    assert sum(len(layer) for layer in fg_layers) == len(terminal_pairs)
    assert tst.check_order_dyn_gates_st(terminal_pairs, fg_layers, layout=layout)
    # the circuit is dense enough that some layer needs two-phase routing
    assert any(
        ri.ancilla_idx != router.default_ancilla_idx(list(ri.path)) or ri.first_part == "target"
        for layer in router.routes_by_layer.values()
        for ri in layer.values()
    )
    for routes in router.routes_by_layer.values():
        _assert_valid_fine_layer(routes)


def test_fine_grained_plus_movable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Optimization with fine-grained routing keeps every gate and places each T-junction in the ancilla region."""
    monkeypatch.chdir(tmp_path)  # optimize_layers writes the schedule to the working directory
    g, data_qubit_locs, layout, terminal_pairs = _cnot_instance(2.4)
    router = utils.TeleportationRouter(
        g, data_qubit_locs, [], valid_path="cc", t=4, metric="exact", use_dag=True, seed=7
    )

    # stimtest=True checks gate count, gate order, paths over data qubits, and shared-phase nodes
    schedule, _improvement_history = router.optimize_layers(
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
        reduce_init_steiner=False,
        vdp_type="fine",
        max_overlap=5,
        stimtest=True,
    )

    num_trees = 0
    for entry in schedule:
        if entry["steiner"] is None:
            continue
        for key_tree, (_path, branch) in entry["steiner"].items():
            control, target, _terminal = key_tree
            route_info = entry["fine_routes"][control, target]
            assert route_info.junction_lo is not None
            assert route_info.junction_hi is not None
            # Every Steiner branch starts inside its CNOT's T-junction window
            assert branch[0] in route_info.path[route_info.junction_lo : route_info.junction_hi + 1]
            # the part routed second moves onto the new terminal
            expected_move = "target" if route_info.first_part == "control" else "control"
            assert entry["move_type"][key_tree] == expected_move
            num_trees += 1
    assert num_trees > 0  # at least one Steiner tree was checked
