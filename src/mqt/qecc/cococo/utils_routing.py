# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Routing Routines for Lattice Surgery Compilation."""

from __future__ import annotations

import collections
import itertools
import logging
import operator
import pathlib
import pickle  # ruff:ignore[suspicious-pickle-import]
import random
import sys
import warnings
from collections import defaultdict
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import networkx as nx
import numpy as np

import mqt.qecc.cococo.internal_testing as tst
from mqt.qecc.cococo import dag_helper

from .types import FirstPart, Gate, RouteInfo, pos

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Sequence

    from .types import VdpDict

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def _save_schedule(schedule: Any, path: str | os.PathLike[str] | None) -> None:  # ruff:ignore[any-type]
    """Save ``schedule`` to ``path`` with ``pickle``, or do nothing if ``path`` is None."""
    if path is None:
        return
    with pathlib.Path(path).open("wb") as f:
        pickle.dump(schedule, f)


SteinerType = dict[tuple[pos, ...], list[list[pos]]]
lock_penalty = 200


class BasicRouter:
    """Basic Routing for CNOT + T gates based on shortest-first VDP solving."""

    factory_times: dict[pos, int]

    def __init__(
        self,
        g: nx.Graph,
        logical_pos: list[pos],
        factory_pos: list[pos],
        valid_path: str,
        t: int,
        metric: str,
        use_dag: bool,
    ) -> None:
        """Class for shortest-first routing based compilation.

        Args:
            g: Macroscopic Routing Graph. Created via mqt.cococo.layouts
            logical_pos: Logical positions on the graph. Also from mqt.cococo.layouts
            factory_pos: Positions of the factories. Also from mqt.cococo.layouts
            valid_path: Either "cc" or "sc" for color code and surface code. However, revisit usefulness of "sc".
            t: Reset time for the factories
            metric: Either "exact" or "crossing", but it is recommended to use "exact". "crossing" works only for pure cnot circuits.
            use_dag: Determines whether DAG structure from qiskit is used or naive sequential layering. It is recommended to use `True`.
        """
        self.g = g
        self.logical_pos = logical_pos
        self.factory_pos = factory_pos
        if valid_path not in {"cc", "sc"}:
            msg = "Other valid path setups are not implemented yet."  # pragma: no cover
            raise NotImplementedError(msg)
        self.valid_path = valid_path
        self.use_dag = use_dag
        self.t = t

        self.factory_times = {}
        for factory in factory_pos:
            self.factory_times.update({factory: t})

        self.logical_pos_temp = None

        self.metric = metric
        if metric not in {"crossing", "exact"}:
            msg = "Other metrics than crossing and exact not implemented yet."  # pragma: no cover
            raise NotImplementedError(msg)

        self.routes_by_layer: dict[int, dict[Gate, RouteInfo]] = defaultdict(dict)
        self.overlap_graphs: dict[int, nx.Graph] = defaultdict(nx.Graph)
        self.node_to_gates_by_layer: dict[int, dict[pos, set[Gate]]] = defaultdict(lambda: defaultdict(set))
        self.fine_allowed_junctions: dict[str | Gate, set[pos]] | None = None

    @staticmethod
    def default_ancilla_idx(path: list[pos]) -> int:
        """Return the default ancilla index as the middle node of `path`."""
        if len(path) < 3:
            msg = f"Path too short for internal ancilla: {path}"
            raise ValueError(msg)
        return len(path) // 2

    @staticmethod
    def build_route_info(
        gate: Gate,
        path: list[pos],
        ancilla_idx: int,
        first_part: FirstPart = "control",
    ) -> RouteInfo:
        """Create the `RouteInfo` of `gate` routed along `path`."""
        return RouteInfo(gate=gate, path=tuple(path), ancilla_idx=ancilla_idx, first_part=first_part)

    @staticmethod
    def path_sc(g: nx.Graph, control: pos, target: pos) -> list[pos]:
        """Find the shortest path with Dijkstra but with constraints for standard sc.

        This means, that control qubits are only entered horizontally, targets vertically.
        thus horizontal bdrys are Z_L and vertical X_L.

        This method is actually useless because the Lookahead optimization in this class is only valid for color code connectivity.
        """
        g_temp = g.copy()
        # for control, remove vertical edges
        vertical_neighbors = [
            (control[0], control[1] + 1),
            (control[0], control[1] - 1),
        ]
        for neigh in vertical_neighbors:
            if (neigh, control) in g_temp.edges() or (control, neigh) in g_temp.edges():
                g_temp.remove_edge(neigh, control)

        # for target, remove horizontal edges
        horizontal_neighbors = [(target[0] + 1, target[1]), (target[0] - 1, target[1])]
        for neigh in horizontal_neighbors:
            if (neigh, target) in g_temp.edges() or (target, neigh) in g_temp.edges():
                g_temp.remove_edge(neigh, target)
        # run dijkstra on the adapted graph
        return cast("list[pos]", nx.dijkstra_path(g_temp, control, target))

    @staticmethod
    def path_cc(g: nx.Graph, control: pos, target: pos) -> list[pos]:
        """Find the shortest path with Dijkstra for a color code architecture.

        There is only constraint: directly neighboring control/target cannot be directly connected.
        Hence, length of path must at least be 3.
        """
        g_temp = g.copy()
        if (control, target) in g_temp.edges():
            g_temp.remove_edge(control, target)
        return cast("list[pos]", nx.dijkstra_path(g_temp, control, target))

    def valid_path_method(self) -> Callable[[nx.Graph, pos, pos], list[pos]]:
        """Calls the correct version of Dijkstra depending on `self.valid_path`."""
        if self.valid_path == "cc":
            return self.path_cc
        if self.valid_path == "sc":
            for n in self.g.nodes():
                if "pos" not in self.g.nodes[n]:
                    msg = "Node does not have pos attribute."
                    raise RuntimeError(msg)  # pragma: no cover
                if self.g.nodes[n]["pos"] != n:
                    msg = """
                            Node pos attribute does not match node label.
                            Make sure you construct the pos of your initial graph like this:

                            g = nx.grid_2d_graph(m, n)
                            pos = {node: node for node in g.nodes()}
                            for node in g.nodes():
                                g.nodes[node]["pos"] = node
                        """
                    raise RuntimeError(msg)  # pragma: no cover
            return self.path_sc

        msg = "Other valid paths not implemented yet."  # pragma: no cover
        raise NotImplementedError(msg)

    @staticmethod
    def split_layer_terminal_pairs(
        terminal_pairs: Sequence[Gate],
    ) -> list[Sequence[Gate]]:
        """Split terminal_pairs into layers of disjoint qubit support.

        Only really needed if self.use_dag=False. If true, it is often computed uselessly.
        """
        layers = []
        current_layer: list[Gate] = []
        used_qubits: set[pos] = set()

        for pair in terminal_pairs:
            if isinstance(pair[0], tuple) and isinstance(pair[1], tuple):  # cnot
                if pair[0] in used_qubits or pair[1] in used_qubits:
                    layers.append(current_layer)
                    current_layer = [pair]
                    used_qubits = set(pair)
                else:
                    current_layer.append(pair)
                    used_qubits.update(list(pair))
            else:  # t
                assert isinstance(pair[0], int)
                assert isinstance(pair[1], int)
                if pair in used_qubits:
                    layers.append(current_layer)
                    current_layer = [pair]
                    used_qubits = {pair}
                else:
                    current_layer.append(pair)
                    used_qubits.update([pair])

        if current_layer:
            layers.append(current_layer)

        return layers

    def find_max_vdp_set(
        self,
        layer: Sequence[Gate],
        logical_pos: list[pos] | None,
        factory_times: dict[pos, int],
    ) -> tuple[VdpDict, Sequence[Gate], dict[pos, int]]:
        """Finds the approximation for a vdp set for some given layer and returns the routing as well as a potential remainder.

        If logical_pos is given as input, you use the input instead of the self.logical_pos
        """
        factory_times_temp = factory_times.copy()
        vdp_dict: VdpDict = {}
        terminal_pairs_remainder = []
        successful_terminals = []  # gather successful terminal pairs
        flag_problem = False
        g_temp = self.g.copy()
        dct_qubits: dict[pos, bool] = {}  # a dct which checks whether a qubit was already used in the layer
        terminal_pairs_current = list(layer).copy()
        flattened_terminals: list[pos] = []
        for item in list(layer).copy():
            if isinstance(item[0], tuple) and isinstance(item[1], tuple):  # cnot
                flattened_terminals.extend(list(item))
            else:  # t
                assert isinstance(item[0], int)
                assert isinstance(item[1], int)
                flattened_terminals.append(item)
        for t in flattened_terminals:
            dct_qubits.update({t: False})
        dct_qubits_copy = dct_qubits.copy()
        flattened_terminals_and_factories = (
            flattened_terminals.copy() + self.factory_pos.copy()
        )  # was using self.flattened before, which was problem because not updated after logical repositioning

        while len(terminal_pairs_current) > 0 and flag_problem is False:
            # gather all possible paths here, between all terminal pairs (cnots) and between all qubits for a tgate with all factories
            paths_temp_lst: list[list[pos]] = []
            # same order, actually redundant but error otherwise
            tp_list: list[Gate] = []
            for t_p in terminal_pairs_current:
                if isinstance(t_p[0], tuple) and isinstance(t_p[1], tuple):  # cnot
                    t_p = cast("tuple[pos, pos]", t_p)
                    g_temp_temp = g_temp.copy()
                    # ADAPT THE GRAPH AND REMOVE ALL LOGICAL DATA PATCHES DESPITE THE t_p
                    if logical_pos is None:
                        nodes_to_remove = [x for x in self.logical_pos if x != t_p[0] and x != t_p[1]]
                    else:
                        nodes_to_remove = [x for x in logical_pos if x != t_p[0] and x != t_p[1]]
                    g_temp_temp.remove_nodes_from(nodes_to_remove)

                    if dct_qubits[t_p[0]] or dct_qubits[t_p[1]]:
                        flag_problem = True
                        break
                    terminals_temp = [
                        pair for pair in flattened_terminals_and_factories.copy() if pair != t_p[0] and pair != t_p[1]
                    ]
                    terminals_temp = list(set(terminals_temp))
                    g_temp_temp.remove_nodes_from(terminals_temp)
                    # find shortest path of t_p
                    try:
                        path = self.valid_path_method()(g_temp_temp, t_p[0], t_p[1])
                        paths_temp_lst.append(path)
                        tp_list.append(t_p)
                    except nx.NetworkXNoPath:
                        # skip the t_p if no path exists
                        pass  # therefore just pass

                else:  # t
                    assert isinstance(t_p[0], int)
                    assert isinstance(t_p[1], int)
                    t_p = cast("pos", t_p)
                    g_temp_temp = g_temp.copy()
                    # ADAPT THE GRAPH AND REMOVE ALL LOGICAL DATA PATCHES DESPITE THE t_p position where the t gate is applied
                    if logical_pos is None:
                        nodes_to_remove = [x for x in self.logical_pos if x != t_p]
                    else:
                        nodes_to_remove = [x for x in logical_pos if x != t_p]
                    g_temp_temp.remove_nodes_from(nodes_to_remove)

                    if dct_qubits[t_p]:
                        flag_problem = True
                        break
                    dist_factories: dict[pos, list[pos]] = {}
                    for factory in self.factory_pos:
                        g_temp_temp2 = g_temp_temp.copy()
                        if factory_times_temp[factory] == 0:  # only include available factories
                            # remove other terminals
                            terminals_temp = [
                                pair for pair in flattened_terminals_and_factories.copy() if pair not in {t_p, factory}
                            ]
                            terminals_temp = list(set(terminals_temp))
                            g_temp_temp2.remove_nodes_from(terminals_temp)
                            try:
                                path = self.valid_path_method()(g_temp_temp2, t_p, factory)
                            except nx.NetworkXNoPath:
                                continue
                            dist_factories.update({factory: path})
                    # choose shortest available path or if no elements in dist_factories, flag_problem = True
                    if len(dist_factories) == 0:
                        pass
                    else:
                        nearest_factory = min(dist_factories, key=lambda k: len(dist_factories[k]))
                        path = dist_factories[nearest_factory]
                        paths_temp_lst.append(path)
                        tp_list.append(t_p)

                if flag_problem:
                    break  # type: ignore[unreachable]

            if len(paths_temp_lst) != 0 and not flag_problem:
                shortest_path = min(paths_temp_lst, key=len)
                shortest_idx = paths_temp_lst.index(shortest_path)  # index in current terminal_pairs_current
                t_p = tp_list[shortest_idx]  # terminal_pairs_current[shortest_idx]
                # update already used qubits based on chosen t_p path
                if isinstance(t_p[0], tuple) and isinstance(t_p[1], tuple):  # cnot
                    dct_qubits[t_p[0]] = True
                    dct_qubits[t_p[1]] = True
                else:  # t
                    assert isinstance(t_p[0], int)
                    assert isinstance(t_p[1], int)
                    dct_qubits[t_p] = True
                    # update the times of the factory patch (which is the position at one end of the path)
                    if shortest_path[0] == t_p:
                        factory_times_temp[shortest_path[-1]] = self.t + 1
                    elif shortest_path[-1] == t_p:
                        factory_times_temp[shortest_path[0]] = self.t + 1
                    else:
                        msg = "Factory not in path."  # pragma: no cover
                        raise RuntimeError(msg)

                # remove nodes from g_temp from path
                for node in shortest_path[1:-1]:
                    g_temp.remove_node(node)
                successful_terminals.append(t_p)
                vdp_dict.update({t_p: shortest_path})

                # remove t_p from terminal_pairs_current
                terminal_pairs_current = [x for x in terminal_pairs_current if x != t_p]

            if len(paths_temp_lst) == 0 or flag_problem:
                terminal_pairs_remainder = [s for s in terminal_pairs_current if s not in successful_terminals]
                dct_qubits = dct_qubits_copy.copy()
                flag_problem = True  # in case the paths_temp_list is empty, you need to set the flag_problem to handle this case as well. otherwise endless loop.

        # check whether the keys in vdp_dict fit the start and end point of the path
        for pair, path in vdp_dict.items():
            start, end = path[0], path[-1]
            if isinstance(pair[1], tuple) and set(pair) != {start, end}:
                msg = f"The path does not coincide with the terminal pair. There is a bug. terminal_pair = {pair} but path = {path}"  # pragma: no cover
                raise RuntimeError(msg)
            if isinstance(pair[1], int) and pair not in {start, end}:
                msg = f"The path does not coincide with the T gate location. There is a bug. terminal_pair = {pair} but path = {path}"  # pragma: no cover
                raise RuntimeError(msg)

        return vdp_dict, terminal_pairs_remainder, factory_times_temp

    @staticmethod
    def ancilla_region_bounds(path_len: int, blocks: list[dict], region: int) -> tuple[int, int]:
        """[lo, hi] range of ancilla indices for `region` of a path.

        `region` == j means the ancilla sits between block j-1 and block j, so blocks
        0..j-1 fall on the control side and blocks j..end on the target side.
        """
        m = len(blocks)
        lo = 1 if region == 0 else blocks[region - 1]["end"] + 1
        hi = (path_len - 2) if region == m else blocks[region]["start"] - 1
        return lo, hi

    @staticmethod
    def overlap_blocks(path: list[pos], other_paths: set[pos]) -> list[dict]:
        """Overlap blocks of `path` against `other_paths`."""
        blocks = []
        start = None
        for i in range(1, len(path) - 1):
            if path[i] in other_paths:
                if start is None:
                    start = i
            elif start is not None:  # end of this block
                blocks.append({"start": start, "end": i - 1})
                start = None  # reset the start for the next block
        if start is not None:  # last block
            blocks.append({"start": start, "end": len(path) - 2})
        return blocks

    @staticmethod
    def is_consecutive(sorted_idxs: list[int]) -> bool:
        """True if the sorted indices form one contiguous block."""
        return all(sorted_idxs[k + 1] - sorted_idxs[k] == 1 for k in range(len(sorted_idxs) - 1))

    @staticmethod
    def block_phase(side: str, first_part: FirstPart) -> int:
        """Phase (1 = routed first, 2 = routed second) in which a path occupies a block that lies on the given side of its ancilla, given which end is routed first."""
        if side == "control":
            return 1 if first_part == "control" else 2
        return 2 if first_part == "control" else 1

    def t_junction_bounds(self, route_info: RouteInfo, overlap_paths: set[pos]) -> tuple[int, int]:
        """[lo, hi] path-index range where a steiner T-junction may attach for a fine-grained route for coarse-grained method, it degenerates to the whole interior [1, len-2]."""
        path = list(route_info.path)
        blocks = self.overlap_blocks(path, overlap_paths)
        a_idx = route_info.ancilla_idx
        assert all(a_idx < b["start"] or a_idx > b["end"] for b in blocks), (
            f"Committed ancilla_idx {a_idx} lies inside an overlap block for gate {route_info.gate}."
        )
        region = sum(1 for b in blocks if b["end"] < a_idx)
        lo, hi = self.ancilla_region_bounds(len(path), blocks, region)
        assert lo <= a_idx <= hi, "internal error: ancilla outside its region bounds"
        return lo, hi

    def direct_overlaps(self, layer_idx: int, route_info: RouteInfo) -> dict[Gate, set[pos]]:
        """Check which existing routes in this layer overlap with the candidate route.

        return dict{gate: set of overlapped nodes}
        """
        node_to_gates = self.node_to_gates_by_layer[layer_idx]  # dict[pos, set[Gate]]
        candidate_nodes = set(route_info.path)

        overlaps: dict[Gate, set[pos]] = defaultdict(set)
        for node in candidate_nodes:
            for other_gate in node_to_gates.get(node, set()):
                if other_gate == route_info.gate:
                    continue
                overlaps[other_gate].add(node)

        return dict(overlaps)

    def local_overlap_graph(self, layer_idx: int, route_info: RouteInfo) -> nx.Graph:
        """Build the local overlap graph containing the candidate route."""
        og = self.overlap_graphs[layer_idx]
        direct_overlaps = self.direct_overlaps(layer_idx, route_info)  # dict[gate, overlap_nodes]
        candidate_gate = route_info.gate

        if not direct_overlaps:  # valid
            h = nx.Graph()
            h.add_node(candidate_gate, route_info=route_info, is_candidate=True)
            return h

        # Collect existing connected components touched by this candidate.
        affected_gates: set[Gate] = set()
        for other_gate in direct_overlaps:
            if og.has_node(other_gate):
                affected_gates.update(nx.node_connected_component(og, other_gate))
            else:
                msg = f"Gate {other_gate} not exists in the graph!"
                raise NotImplementedError(msg)

        h = og.subgraph(affected_gates).copy()  # copy only affected part
        h.add_node(candidate_gate, route_info=route_info, is_candidate=True)  # add candidate

        # Add candidate overlap edges.
        for other_gate, overlap_nodes in direct_overlaps.items():
            h.add_edge(
                candidate_gate,
                other_gate,
                overlap_nodes=set(overlap_nodes),
                num_overlap=len(overlap_nodes),
                is_candidate_edge=True,
            )

        return h

    def one_cut_coloring(self, local_og: nx.Graph) -> tuple[bool, dict[Gate, RouteInfo] | None, str]:
        """Find the one-cut coloring of a single overlap component.

        Two-phase model: each path is split at ancilla position into a first part (phase 1)
        and a second part (phase 2). All first parts must be pairwise node-disjoint and
        all second parts pairwise node-disjoint.

        The routine re-solves the whole component: it may re-assign the ancilla_idx and
        first_part of already committed paths as well as the new candidate. On success
        it returns (True, {gate: updated RouteInfo for every gate}, reason).
        """
        gates = list(local_og.nodes)
        route_infos = {g: local_og.nodes[g]["route_info"] for g in gates}

        # reject if any grid node shared by >= 3 paths
        node_count: dict[pos, int] = defaultdict(int)
        for gt in gates:
            for node in route_infos[gt].path:
                node_count[node] += 1
        if any(c >= 3 for c in node_count.values()):
            return False, None, "A grid node is shared by >= 3 paths."

        # build each gate's overlap blocks from the component's edges.
        idx_of = {g: {node: i for i, node in enumerate(route_infos[g].path)} for g in gates}
        blocks_by_gate: dict[Gate, list[dict]] = {g: [] for g in gates}

        for g, h in local_og.edges:
            overlap_nodes = local_og[g][h].get("overlap_nodes")
            if not overlap_nodes:
                return False, None, f"Edge {g}-{h} carries no overlap_nodes."

            ig = sorted(idx_of[g][n] for n in overlap_nodes)  # index of overlap_nodes in g
            ih = sorted(idx_of[h][n] for n in overlap_nodes)  # index of overlap_nodes in h
            if not self.is_consecutive(ig) or not self.is_consecutive(ih):
                return (False, None, f"Overlap between {g} and {h} is not a single consecutive block.")
            # this route overlaps neighbor h from index start to index end
            blocks_by_gate[g].append({"start": ig[0], "end": ig[-1], "neighbor": h})
            blocks_by_gate[h].append({"start": ih[0], "end": ih[-1], "neighbor": g})

        # sort the overlap blocks with start
        for g in gates:
            blocks_by_gate[g].sort(key=operator.itemgetter("start"))

        # enumerate placement options for every gate(ancilla region x first_part)
        options_by_gate: dict[Gate, list[dict]] = {}
        for g in gates:
            path_len = len(route_infos[g].path)
            blocks = blocks_by_gate[g]
            gate_options: list[dict] = []
            for region in range(len(blocks) + 1):
                lo, hi = self.ancilla_region_bounds(path_len, blocks, region)
                if lo > hi:
                    continue  # no room for an ancilla in this gap
                for first_part in ("control", "target"):
                    # decide whether each overlap block lies on the control side or target side of the ancilla
                    phase_of_block = {
                        b["neighbor"]: self.block_phase(
                            "control" if bi < region else "target",
                            first_part,
                        )
                        for bi, b in enumerate(blocks)
                    }
                    gate_options.append({
                        "lo": lo,
                        "hi": hi,
                        "first_part": first_part,
                        "phase_of_block": phase_of_block,
                    })

            if not gate_options:
                return False, None, f"No room to place an ancilla on gate {g}."
            options_by_gate[g] = gate_options

        # Backtracking search
        chosen: dict[Gate, dict] = {}

        def consistent(g: Gate, opt: dict) -> bool:
            for h, h_opt in chosen.items():
                # shared node cannot be routed in the same phase
                if local_og.has_edge(g, h) and opt["phase_of_block"][h] == h_opt["phase_of_block"][g]:
                    return False
            return True

        # choosing an option for gates[i], the gates before i have already been assigned.
        def backtrack(i: int) -> bool:
            if i == len(gates):  # done
                return True
            g = gates[i]
            for opt in options_by_gate[g]:
                if consistent(g, opt):
                    chosen[g] = opt
                    if backtrack(i + 1):
                        return True
                    del chosen[g]  # undo the choice if fails
            return False

        if not backtrack(0):
            return (False, None, "No phase assignment satisfies the two-phase disjointness constraints.")

        # final choice for gates in local overlap graph
        updated: dict[Gate, RouteInfo] = {}
        for g in gates:
            opt = chosen[g]  # choice option
            ancilla_idx = random.randint(opt["lo"], opt["hi"])  # ruff:ignore[suspicious-non-cryptographic-random-usage]
            updated[g] = replace(
                route_infos[g],
                ancilla_idx=ancilla_idx,
                first_part=opt["first_part"],
            )

        return True, updated, f"Valid strict_k assignment for {len(gates)} paths."

    def find_fine_grained_vdp(
        self,
        layer_idx: int,
        layer: Sequence[Gate],
        logical_pos: list[pos] | None,
        factory_times: dict[pos, int],  # ruff:ignore[unused-method-parameter]
        max_overlap: int = 5,
    ) -> list[Gate]:
        """This is the fine-grained version of the find_max_vdp_set function."""
        paths_current_layer = []
        gates_current_layer = list(layer)
        remainder_terminal_pairs = []
        for gate in gates_current_layer:
            control, target = cast("tuple[pos, pos]", gate)
            g_temp = self.g.copy()
            nodes_to_remove = [
                x for x in (self.logical_pos if logical_pos is None else logical_pos) if x not in {control, target}
            ]
            g_temp.remove_nodes_from(nodes_to_remove)

            try:
                path = self.valid_path_method()(g_temp, control, target)
            except nx.NetworkXNoPath:
                remainder_terminal_pairs.append(gate)
                continue

            route_info = self.build_route_info(gate, path, self.default_ancilla_idx(path), "control")
            if paths_current_layer:
                local_og = self.local_overlap_graph(layer_idx, route_info)
                n = local_og.number_of_nodes()
                if n == 1:  # no overlap with any committed route in this layer
                    paths_current_layer.append(path)
                    self.commit_route(layer_idx, route_info)
                    continue

                within_cap = n <= max_overlap
                if within_cap:
                    valid, updated, _reason = self.one_cut_coloring(local_og)
                else:
                    valid, updated, _reason = (False, None, f"Component size {n} exceeds.")

                if valid and updated is not None:
                    self.commit_component(layer_idx, route_info.gate, updated)
                    paths_current_layer.append(path)
                    continue

                # Alternative route: re-route using unoccupied nodes
                nodes_occupied = [node for old_path in paths_current_layer for node in old_path]
                g_temp.remove_nodes_from(nodes_occupied)
                try:
                    alt_path = self.valid_path_method()(g_temp, control, target)  # find an alternative path
                    alt_info = self.build_route_info(gate, alt_path, self.default_ancilla_idx(alt_path), "control")
                    paths_current_layer.append(alt_path)
                    self.commit_route(layer_idx, alt_info)
                except nx.NetworkXNoPath:  # no path found
                    remainder_terminal_pairs.append(gate)
            else:
                paths_current_layer.append(path)
                self.commit_route(layer_idx, route_info)

        # The layer's routing is final here: store each route's allowed steiner T-junction region for later use
        node_to_gates = self.node_to_gates_by_layer[layer_idx]
        for gate, route_info in self.routes_by_layer[layer_idx].items():
            other_nodes = {node for node, gates in node_to_gates.items() if gates - {gate}}
            route_info.junction_lo, route_info.junction_hi = self.t_junction_bounds(route_info, other_nodes)

        return remainder_terminal_pairs

    def commit_component(self, layer_idx: int, candidate_gate: Gate, updated: dict[Gate, RouteInfo]) -> None:
        """Commit a validated overlap component.

        The existing routes only change ancilla index and first part (paths remain unchanged),
        while the new candidate is fully committed via `commit_route`.
        """
        # info (ancilla/first part) update for existing routes
        for gate, info in updated.items():
            if gate == candidate_gate:
                continue
            self.routes_by_layer[layer_idx][gate] = info
            if self.overlap_graphs[layer_idx].has_node(gate):
                self.overlap_graphs[layer_idx].nodes[gate]["route_info"] = info

        self.commit_route(layer_idx, updated[candidate_gate])

    def commit_route(self, layer_idx: int, route_info: RouteInfo) -> None:
        """Commit a valid new route."""
        gate = route_info.gate
        node_to_gates = self.node_to_gates_by_layer[layer_idx]
        self.routes_by_layer[layer_idx][gate] = route_info  # store route

        og = self.overlap_graphs[layer_idx]
        og.add_node(gate, route_info=route_info)  # add node

        for node in set(route_info.path):
            # all gates crossing `node`
            existing_gates = node_to_gates[node]  # set[Gate]
            for other_gate in existing_gates:
                if other_gate == gate:
                    continue
                if self.overlap_graphs[layer_idx].has_edge(gate, other_gate):  # overlaps
                    og[gate][other_gate]["overlap_nodes"].add(node)
                    og[gate][other_gate]["num_overlap"] = len(og[gate][other_gate]["overlap_nodes"])
                else:
                    og.add_edge(gate, other_gate, overlap_nodes={node}, num_overlap=1)
            existing_gates.add(gate)  # update node_to_gates

    def push_remainder_into_layers(
        self,
        layers: list[Sequence[Gate]],
        remainder: Sequence[Gate],
        delete_layer_zero: bool = True,
    ) -> list[Sequence[Gate]]:
        """Updates a copy of layers_cnot_t (removed used stuff and takes remainder of previous layer, pushes through).

        Only really needed if self.use_dag=False. If true, it is often computed uselessly.

        Args:
            layers: given layers
            remainder: remaining gates which could not be routed so far in current layer.
            delete_layer_zero: whether 0th layer is deleted or not.

        Returns:
            layered gates with remainder being pushed into next layer.
        """
        initial_layers = layers.copy()
        if delete_layer_zero:
            if len(initial_layers) > 1:
                del initial_layers[0]  # delete already processed layer (remainder was part of this layer)
            elif len(initial_layers) == 1 and len(remainder) != 0:
                del initial_layers[0]
        i = 0
        flag = True
        while flag is True:
            try:
                initial_layers[i] = list(remainder) + list(
                    initial_layers[i]
                )  # push remainder in front of the new zeroth entry (previously entry 1)
            except IndexError:  # if no further initial_layer[i] available but still the previous layer was split
                initial_layers.append(remainder)
            layers = self.split_layer_terminal_pairs(initial_layers[i])
            if len(layers) == 1:
                # adding remainder to initial_layers[0] caused no conflict, so we are finished
                break
            if len(layers) >= 2:  # push further through
                initial_layers[i] = layers[0]
                remainder = [item for sublayer in layers[1:] for item in sublayer]
                i += 1
            else:
                msg = f"Something weird happened during pushing remainders. len(layers)={len(layers)}, layers = {layers}"  # pragma: no cover
                raise RuntimeError(msg)

        return initial_layers

    def find_total_vdp_layers_dyn(
        self,
        next_layers: list[Sequence[Gate]],
        logical_pos: list[pos],
        factory_times: dict[pos, int],
        layout: dict[int, pos],
        testing: bool = False,
    ) -> tuple[
        list[VdpDict] | None,
        dict[pos, int],
    ]:
        """Finds all routes for given logical layers called `next_layers`.

        This is only used if self.use_dag = False

        Dynamically pushes remaining gates into the next layers.
        """
        if self.use_dag and layout is None:
            msg = "If self.use_dag=True you need to enter a layout in find_total_vdp_layers_dyn"  # type: ignore[unreachable] # pragma: no cover
            raise ValueError(msg)

        factory_times_temp = factory_times.copy()
        terminal_pairs = []
        for layer in next_layers:
            terminal_pairs += layer
        layers_cnot_t_orig = next_layers.copy()
        vdp_layers: list[VdpDict] = []

        layers_cnot_t_prev = None

        stuck_counter = 0

        terminal_pairs_temp = []
        for layer_temp in layers_cnot_t_orig:
            terminal_pairs_temp += layer_temp
        dag = dag_helper.terminal_pairs_into_dag(terminal_pairs_temp, layout)

        while len(layers_cnot_t_orig) > 0:
            layer_idx: int = 0  # since we adapt the layers_cnot_t_orig inplace, always layer=0 needed

            if self.use_dag:
                current_layer = dag_helper.extract_layer_from_dag(dag, layout, layer_idx)  # layer=0
            else:
                current_layer = layers_cnot_t_orig[layer_idx]

            vdp_dict, terminal_pairs_remainder, factory_times_temp = self.find_max_vdp_set(
                current_layer,
                logical_pos=logical_pos,
                factory_times=factory_times_temp,  # !IMPORTANT: logical_pos is not taken from self.logical_pos here, because it would be overwritten too often in the annealing procedure. but we need to compute the metric correctly with this _dyn method
            )  # layer is successively reordered within find_max_vdp_set

            keys: list[str | Gate] = []
            for lst in vdp_layers:
                keys += list(lst.keys())
            if layers_cnot_t_prev == layers_cnot_t_orig and len(keys) == len(terminal_pairs):
                break
            layers_cnot_t_prev = layers_cnot_t_orig.copy()

            if len(vdp_dict) == 0:
                stuck_counter += 1
            if stuck_counter > 10 * self.t:
                return None, factory_times_temp  # need a stuck counter!!!

            for key in factory_times_temp:
                if factory_times_temp[key] != 0:
                    factory_times_temp[key] -= 1

            vdp_layers.append(vdp_dict)
            if self.use_dag:
                initial_layers_update, dag = dag_helper.push_remainder_into_layers_dag(
                    dag, terminal_pairs_remainder, layout, current_layer
                )
            else:
                initial_layers_update = self.push_remainder_into_layers(layers_cnot_t_orig, terminal_pairs_remainder)
            layers_cnot_t_orig = initial_layers_update
            if len(layers_cnot_t_orig) == 0:
                break

        # it might be possible that there are bugs. hence, check whether vdp layers really contains as main paths as there are gates.
        keys = []
        for lst in vdp_layers:
            keys += lst.keys()
        assert len(keys) == len(terminal_pairs), (
            f"The dynamic routing has a bug. There are {len(terminal_pairs)} to be routed, but the final vdp_layers only has {len(keys)} paths."
        )

        if testing:
            if tst.check_order_dyn_gates_st(terminal_pairs, vdp_layers, layout=layout):
                logger.info("stim test succeeded for standard routing (:")
            else:
                logger.info("stim test failed - THERE IS A PROBLEM!")
            if tst.check_duplicate_nodes_per_layer_st(vdp_layers):
                logger.info("no duplicates found in standard routing (:")

            if logical_pos is None:
                if tst.check_path_on_logical_st(vdp_layers, self.logical_pos):  # type: ignore[unreachable]
                    logger.info("paths do not occupy logical pos (:")
            elif tst.check_path_on_logical_st(vdp_layers, logical_pos):
                logger.info("paths do not occupy logical pos (:")
            if tst.test_times_t_gates_st(vdp_layers, self.t, self.factory_pos):
                logger.info("Reset times make sense, all good(:")

        return vdp_layers, factory_times_temp

    def find_total_fine_grained_vdp_dyn(
        self,
        layers: list[Sequence[Gate]],
        logical_pos: list[pos],
        factory_times: dict[pos, int],
        max_overlap: int,
        layout: dict[int, pos],
        testing: bool = False,
    ) -> tuple[list[VdpDict] | None, None]:
        """`max_overlap`: int.

        This is the parallel version of find_total_vdp_layers_dyn for the fine-grained scheme
        Returns (fg_layers, None), where `fg_layers` is a list of per-layer
        {gate: path} dicts ordered by layer index.
        """
        if self.use_dag and layout is None:
            msg = "If self.use_dag=True, layout must be provided."
            raise ValueError(msg)

        # Optional but recommended: clear previous fine-grained routing state
        self.routes_by_layer.clear()
        self.overlap_graphs.clear()
        self.node_to_gates_by_layer.clear()

        remaining_layers: list[Sequence[Gate]] = [list(layer) for layer in layers]
        terminal_pairs = []
        for layer in layers:
            terminal_pairs += layer

        # Build DAG if needed
        if self.use_dag:
            terminal_pairs_temp = []
            for layer in remaining_layers:
                terminal_pairs_temp += layer

            dag = dag_helper.terminal_pairs_into_dag(
                terminal_pairs_temp,
                layout,
            )
        else:
            dag = None

        fine_layer_idx = 0
        stuck_counter = 0

        while remaining_layers:
            current_layer = dag_helper.extract_layer_from_dag(dag, layout, 0) if self.use_dag else remaining_layers[0]

            terminal_pairs_remainder = self.find_fine_grained_vdp(
                fine_layer_idx, current_layer, logical_pos, factory_times, max_overlap
            )

            # progress check, bail after enough consecutive stalls
            if len(terminal_pairs_remainder) >= len(current_layer):
                stuck_counter += 1
            if stuck_counter > 10 * self.t:
                return None, None

            if self.use_dag:
                remaining_layers, dag = dag_helper.push_remainder_into_layers_dag(
                    dag,
                    terminal_pairs_remainder,
                    layout,
                    current_layer,
                )
            else:
                remaining_layers = self.push_remainder_into_layers(
                    remaining_layers,
                    terminal_pairs_remainder,
                    delete_layer_zero=True,
                )
            fine_layer_idx += 1

        fg_layers: list[VdpDict] = [
            {gate: list(ri.path) for gate, ri in self.routes_by_layer[i].items()} for i in sorted(self.routes_by_layer)
        ]

        if testing:
            # the layout is fixed during this routing, so the standard order check applies
            if tst.check_order_dyn_gates_st(terminal_pairs, fg_layers, layout=layout):
                logger.info("stim test succeeded for fine grained routing (:")
            else:
                logger.info("stim test failed - THERE IS A PROBLEM!")

            if tst.check_path_on_logical_st(fg_layers, self.logical_pos if logical_pos is None else logical_pos):
                logger.info("paths do not occupy logical pos (:")

            if tst.check_phase_disjoint_fg(self.routes_by_layer):
                logger.info("no duplicates found in fine-grained routing (:")
            else:
                logger.info("Problematic! Nodes are used by two paths")

        return fg_layers, None

    def count_crossings(self, layers: Sequence[Sequence[tuple[pos, pos]]], logical_pos_temp: list[pos]) -> int:
        """Heuristic energy function to minimize.

        Computes number of crossings of Dijkstra paths without constraints.
        If there is a shortest path which is not possible at all (due to locking), then add high, hard coded penalty.
        This only works for CNOT circuits only.
        """
        total_penalty = 0
        lst_crossings = []
        for layer in layers:
            paths = []
            for t_p in layer:
                g_temp = self.g.copy()  # this is duplicate code from `order_terminal_pairs`
                terminal_pairs_flattened = [pair for sublist in layer for pair in sublist]
                terminals_temp = [pair for pair in terminal_pairs_flattened if pair != t_p[0] and pair != t_p[1]]
                terminals_temp = list(set(terminals_temp))
                g_temp.remove_nodes_from(terminals_temp)
                nodes_to_remove = [
                    x for x in logical_pos_temp if x != t_p[0] and x != t_p[1]
                ]  # these are also necessary since logical vertices which are not used in the layer are important nevertheless.
                g_temp.remove_nodes_from(nodes_to_remove)
                try:
                    path = self.valid_path_method()(g_temp, t_p[0], t_p[1])
                    paths.append(path)
                except nx.NetworkXNoPath:
                    total_penalty += lock_penalty
            # check the paths for overlaps
            # Create a mapping of elements to the sublists they appear in
            element_to_sublists = collections.defaultdict(set)
            for i, sublist in enumerate(paths):
                for element in sublist:
                    element_to_sublists[element].add(i)
            # Count crossings (pairwise sublist overlaps for each element)
            crossing_count = 0
            for sublists in element_to_sublists.values():
                if len(sublists) > 1:
                    crossing_count += len(list(itertools.combinations(sublists, 2)))
            lst_crossings.append(crossing_count)

        return sum(lst_crossings) + total_penalty

    def count_crossings_per_layer(
        self,
        layers: Sequence[Sequence[Gate]],
        t_crossings: bool = False,
    ) -> list[int]:
        """Counts the crossings of the simple paths between cnots and between shortest factory to qubit path (respecting terminals and factory positions) per layer.

        Args:
            layers: circuit layers.
            t_crossings: decides whether the crossings to the factory are included (true) or not (false).

        Returns:
            Number of crossings per initial layer. len is len(self.layers_cnot_t_orig)
        """
        lst_crossings = []
        flattened_terminals_and_factories = cast("list[Gate]", self.factory_pos.copy())
        for layer in layers:
            temp: list[pos] = []
            for item in layer:
                if isinstance(item[0], tuple) and isinstance(item[1], tuple):  # cnot
                    temp.extend(list(item))
                else:  # t
                    assert isinstance(item[0], int)
                    assert isinstance(item[1], int)
                    temp.append(item)
            flattened_terminals_and_factories += temp

        for layer in layers:
            paths: list[list[pos]] = []
            for t_p in layer:
                g_temp = self.g.copy()
                if isinstance(t_p[0], tuple) and isinstance(t_p[1], tuple):  # cnot
                    terminals_temp = [
                        pair for pair in flattened_terminals_and_factories.copy() if pair != t_p[0] and pair != t_p[1]
                    ]
                    terminals_temp = list(set(terminals_temp))
                    g_temp.remove_nodes_from(terminals_temp)
                    try:
                        path = nx.dijkstra_path(g_temp, t_p[0], t_p[1])
                        paths.append(path)
                    except nx.NetworkXNoPath as exc:
                        msg = (  # pragma: no cover
                            "Your choice of terminal pairs locks in at least one terminal. "
                            "Reconsider your choice of terminal pairs."
                        )
                        raise ValueError(msg) from exc

                elif t_crossings:
                    # gather distances to each factory to greedily choose the shortest path
                    dist_factories: dict[pos, list[pos]] = {}
                    for factory in self.factory_pos:
                        g_temp = self.g.copy()
                        terminals_temp = [
                            pair for pair in flattened_terminals_and_factories.copy() if pair not in {t_p, factory}
                        ]
                        terminals_temp = list(set(terminals_temp))
                        g_temp.remove_nodes_from(terminals_temp)
                        try:
                            path = nx.dijkstra_path(g_temp, t_p, factory)
                        except nx.NetworkXNoPath as exc:
                            msg = (  # pragma: no cover
                                "Your choice of terminal pairs locks in at least one terminal. "
                                "Reconsider your choice of terminal pairs."
                            )
                            raise ValueError(msg) from exc
                        dist_factories.update({factory: path})
                    # choose shortest factory path
                    nearest_factory = min(dist_factories, key=lambda k: len(dist_factories[k]))
                    paths.append(dist_factories[nearest_factory])
            # check the paths for overlaps
            # Create a mapping of elements to the sublists they appear in
            element_to_sublists = collections.defaultdict(set)
            for i, sublist in enumerate(paths):
                for element in sublist:
                    element_to_sublists[element].add(i)
            # Count crossings (pairwise sublist overlaps for each element)
            crossing_count = 0
            for sublists in element_to_sublists.values():
                if len(sublists) > 1:
                    crossing_count += len(list(itertools.combinations(sublists, 2)))
            lst_crossings.append(crossing_count)
        return lst_crossings


class TeleportationRouter(BasicRouter):
    """Compilation routine that exploits CNOT + teleportation steps."""

    def __init__(
        self,
        g: nx.Graph,
        logical_pos: list[pos],
        factory_pos: list[pos],
        valid_path: str,
        t: int,
        metric: str,
        use_dag: bool,
        seed: int,
    ) -> None:
        """Compilation routine that exploits CNOT + teleportation steps based on BasicRouter.

        Args:
            g: Macroscopic Routing Graph. Created via mqt.cococo.layouts
            logical_pos: Logical positions on the graph. Also from mqt.cococo.layouts
            factory_pos: Positions of the factories. Also from mqt.cococo.layouts
            valid_path: Either "cc" or "sc" for color code and surface code. However, revisit usefulness of "sc".
            t: Reset time for the factories
            metric: Either "exact" or "crossing", but it is recommended to use "exact". Using "crossing" is not safe (as it is not tested and not fully implemented.)
            use_dag: Determines whether DAG structure from qiskit is used or naive sequential layering. It is recommended to use `True`.
            seed: Seed for the randomized parts in the optimization.
        """
        super().__init__(g, logical_pos, factory_pos, valid_path, t, metric, use_dag)
        self.seed = seed
        random.seed(seed)

    def initialize_steiner(
        self,
        vdp_dict: VdpDict,
        steiner_init_type: str,
        layers: list[Sequence[Gate]] | None = None,
        k_lookahead: int | None = None,
        fine_routes: dict[Gate, RouteInfo] | None = None,
    ) -> SteinerType:
        """Initialize a random steiner tree per path which are non-overlapping.

        This initialization depends on the vdp_dict you already have for your current layer. This is fixed, it only tries to find additional terminal of a 3-terminal steiner tree.

        If layers and k_lookahead are not None, only a limited number of trees is initialized; namely only for the qubits which are actually used in layers[:k_lookahead]. Other qubits are not moved.
        However, this turned out not to be really useful, because movements can be relevant even if this constraint does not hold.
        Therefore, layers and k_lookahead default to None.
        """
        # allowed T-junction nodes per gate; stays None in coarse mode
        self.fine_allowed_junctions = {} if fine_routes is not None else None

        vdp_dict_reduced = vdp_dict.copy()
        # find out which qubits are actually moved in layers[:k_lookahead]
        if layers is not None and k_lookahead is not None:
            layers_temp = layers[:k_lookahead]
            terminals = []
            for layer in layers_temp:
                terminals += layer
            qubits_k_lookahead = [t for outer in terminals for t in outer]
            # remove those from vdp_dict which are not used, such that no tree is created for them
            vdp_dict_reduced = {}
            for key, val in vdp_dict.items():
                if key[0] in qubits_k_lookahead or key[1] in qubits_k_lookahead:
                    vdp_dict_reduced.update({key: val})

        # remove the nodes from the graph which are already occupied by the magic/logical patches
        # we allow the 3-terminal to be placed on the path, thus the graph must be adapted per terminal choice
        # because for path a, you can place the terminal along path a, but not along path b
        g_temp = self.g.copy()
        g_temp.remove_nodes_from(self.factory_pos)
        g_temp.remove_nodes_from(self.logical_pos)

        if steiner_init_type not in {"full_random", "on_path_random"}:
            msg = "Make sure that `steiner_init_type` is either full_random or on_path_random. Other possibilities not implemented yet."  # pragma: no cover
            raise NotImplementedError(msg)

        steiner_dct: SteinerType = {}
        # for each already present path, choose one random ancilla terminal which is allowed to be on the same path, but not on another path
        for key, path in vdp_dict_reduced.items():
            if isinstance(key, str) and key.startswith("idle"):
                continue  # we do not want to create a tree at an idling path!
            other_paths = [
                pos for keyy, path in vdp_dict.items() if keyy != key for pos in path
            ]  # collect all terminals occupied by other paths which is not the present one, this also captures potential idling paths.
            g_temp_temp = g_temp.copy()
            g_temp_temp.remove_nodes_from(other_paths)
            # choose some node on the path randomly
            flag = False
            pathcopy = path.copy()
            path = path[  # ruff:ignore[redefined-for-or-with-target]
                1:-1
            ]  # remove last and first node from the list because those are logical data patches
            random.shuffle(path)

            # candidates for T-junction
            if fine_routes is not None and key in fine_routes:
                ri = fine_routes[key]
                lo = getattr(ri, "junction_lo", None)
                hi = getattr(ri, "junction_hi", None)
                if lo is None or hi is None:
                    msg_0 = "junction lower/upper bound is empty"
                    raise NotImplementedError(msg_0)
                junction_candidates = pathcopy[lo : hi + 1]
            else:
                junction_candidates = pathcopy[
                    1:-1
                ]  # remove last and first node from the list because those are logical data patches
            random.shuffle(junction_candidates)
            if self.fine_allowed_junctions is not None:
                self.fine_allowed_junctions[key] = set(junction_candidates)

            if steiner_init_type == "full_random":
                for node_on_path in junction_candidates:  # loop in case a random node has  no other reachable nodes
                    # determine all reachable nodes from that chosen node
                    current_path_nodes = [node for node in path if node != node_on_path]
                    g_temp_temp.remove_nodes_from(current_path_nodes)
                    reachable_nodes = list(nx.single_source_shortest_path_length(g_temp_temp, node_on_path).keys())
                    if reachable_nodes:
                        flag = True
                        break  # if there is a reachable node found, take it, otherwise try another random node
                if not flag:
                    continue  # skip this path if no reachable node found
                # select a random reachable node
                terminal_node: pos = random.choice(reachable_nodes)  # ruff:ignore[suspicious-non-cryptographic-random-usage]
                # determine the path between the node which is ensured on the path and the terminal
                path_steiner: list[pos] = nx.dijkstra_path(g_temp_temp, node_on_path, terminal_node)
                paths_lst_temp: list[list[pos]] = []  # collect all paths from path1[1:-1] to new_terminal
                for node_on_path in path:
                    try:
                        path_temp = nx.dijkstra_path(g_temp_temp, node_on_path, terminal_node)
                        paths_lst_temp.append(path_temp)
                    except (nx.NetworkXNoPath, nx.NodeNotFound):
                        pass
                if paths_lst_temp:
                    path_steiner = min(paths_lst_temp, key=len)
            elif steiner_init_type == "on_path_random":
                # just choose a random terminal ON the path
                terminal_node = random.choice(junction_candidates)  # ruff:ignore[suspicious-non-cryptographic-random-usage]
                # terminal on the path does not need an extended path, but list should not be empty, otherwise error.
                path_steiner = [terminal_node]
            else:
                msg = "steiner_init_type must be on_path_random or full_random."  # pragma: no cover
                raise ValueError(msg)
            # add to list
            if isinstance(key[0], tuple) and isinstance(key[1], tuple):  # cnot
                tup = (*key, terminal_node)
            else:  # t
                assert isinstance(key[0], int)
                assert isinstance(key[1], int)
                tup = (key, terminal_node)
            steiner_dct.update({cast("tuple[pos, ...]", tup): [pathcopy, path_steiner]})
            # also remove the nodes from the graph such that no overlapping steiner trees can be generated
            g_temp.remove_nodes_from(path_steiner)
        return steiner_dct

    def perturbation(
        self, steiner_dct: SteinerType, radius: int, vdp_dict: dict[str | Gate, list[pos]]
    ) -> tuple[SteinerType, nx.Graph]:
        """Computes a perturbation of a given collection of trees within a given radius of edges around the current terminal.

        For each tree in steiner_dct a new location of the 3rd terminal is updated randomly.
        """

        def allowed_starts(key_tree: tuple[pos, ...], path1: list[pos]) -> list[pos]:
            """Candidate T-junction nodes.

            In fine-grained mode
            the junction may only sit in the committed ancilla's region.
            """
            allowed = None
            if len(key_tree) == 3 and self.fine_allowed_junctions:
                allowed = self.fine_allowed_junctions.get((key_tree[0], key_tree[1]))
            if allowed is None:
                return path1[1:-1]
            return [n for n in path1[1:-1] if n in allowed]

        if self.logical_pos_temp is None:
            msg = "Need to initialize logical pos temp properly in a summarizing method."  # pragma: no cover
            raise RuntimeError(msg)
        g_temp = self.g.copy()  # type: ignore[unreachable]
        g_temp.remove_nodes_from(self.factory_pos)
        g_temp.remove_nodes_from(
            self.logical_pos_temp
        )  # logical pos temp must be successively updated in a loop where you apply multiple perturbations

        steiner_dct_update = steiner_dct.copy()
        # used_nodes = set()
        new_terminal = None

        for key_tree, (path1, path2) in steiner_dct.items():
            # determine whether tree corresponds to a CNOT or T gate
            if len(key_tree) == 3:
                (a, b, terminal) = key_tree
                other_paths = [
                    pos
                    for keyy, path in steiner_dct_update.items()
                    if keyy != (a, b, terminal)
                    for pos in path[0][1:-1]
                ]
                other_paths += [
                    pos for keyy, path in steiner_dct_update.items() if keyy != (a, b, terminal) for pos in path[1]
                ]  # not 1:-1 because 3rd terminal is not allowed to be part of other terminal path
            elif len(key_tree) == 2:
                (a, terminal) = key_tree
                other_paths = [
                    pos for keyy, path in steiner_dct_update.items() if keyy != (a, terminal) for pos in path[0][1:-1]
                ]
                other_paths += [
                    pos for keyy, path in steiner_dct_update.items() if keyy != (a, terminal) for pos in path[1]
                ]
            else:
                msg = "Something is wrong with the allocation of keys in the steiner_dict"  # pragma: no cover
                raise RuntimeError(msg)

            # a terminal can be placed on the path. in this case you are NOT allowed to remove it! the above somehow sometimes add terminal, hence remove it again
            if terminal in other_paths:
                other_paths.remove(terminal)
            if path2[0] in other_paths:
                other_paths.remove(path2[0])

            g_temp_temp = g_temp.copy()
            g_temp_temp.remove_nodes_from(other_paths)

            # remove nodes from vdp dict (the tree is not allowed to be on or cross another path)
            for path_label, path in vdp_dict.items():
                if isinstance(path_label, str):
                    nodes_to_delete = path[1:]  # for idle move you need to delete more
                elif isinstance(path_label[0], tuple):  # cnot
                    nodes_to_delete = path[1:-1]
                elif isinstance(path_label[0], int):  # t
                    nodes_to_delete = path[1:]
                for node in nodes_to_delete:
                    if node in g_temp_temp.nodes() and node not in path1 + path2:  # {terminal, path2[0]}
                        g_temp_temp.remove_node(node)
            # find "neighborhood" of the terminal
            neighborhood = set(nx.single_source_shortest_path_length(g_temp_temp, terminal, cutoff=radius).keys())
            # the single source shortest path,... ensures that only reachable nodes are included
            # choose one of them
            if len(neighborhood) == 1:  # if only one neighbor, i.e. the terminal itself
                # new_terminal = None #to skip the updating of the root node below.
                break
            starts = None if key_tree[0] == "idle" else allowed_starts(key_tree, path1)
            path_terminal: list[pos] = []
            while True:
                new_terminal = random.choice(list(neighborhood))  # ruff:ignore[suspicious-non-cryptographic-random-usage]
                if new_terminal == terminal:  # do not want same terminal again
                    continue
                try:
                    # path2[0] is the connecting node on the path
                    path_terminal = nx.dijkstra_path(g_temp_temp, path2[0], new_terminal)
                except nx.NetworkXNoPath:
                    warnings.warn("If this is called you need to check why this is happening.")  # ruff:ignore[no-explicit-stacklevel]
                if path_terminal:
                    break

            # (A) loop to possibly find shorter path_terminal
            paths_lst_temp: list[list[pos]] = []  # collect all paths from path1[1:-1] to new_terminal
            for node_on_path in starts:
                try:
                    path_temp = nx.dijkstra_path(g_temp_temp, node_on_path, new_terminal)
                    paths_lst_temp.append(path_temp)
                except nx.NetworkXNoPath:
                    pass
            if paths_lst_temp:
                path_terminal = min(paths_lst_temp, key=len)

            # delete old entry and add new with updated key
            steiner_dct_update.pop(key_tree, None)
            if len(key_tree) == 3:
                (a, b, terminal) = key_tree
                new_key_tree = (a, b, new_terminal)
            elif len(key_tree) == 2:
                (a, terminal) = key_tree
                new_key_tree = (a, new_terminal)
            steiner_dct_update[new_key_tree] = [path1, path_terminal]
            # remove_branch_nodes += path_terminal

        # it is possible that (A) does not capture everything, as the terminal path may change in a later iteration and thus make even shorter paths possible.
        if (
            new_terminal is not None
        ):  # if the neighborhood has 1 item only, the above breaks. then we do not want to do this reduction.
            steiner_dct_update_second = steiner_dct_update.copy()
            for key_tree, (path1, path2) in steiner_dct_update.items():
                if len(key_tree) == 3:
                    (a, b, terminal) = key_tree
                elif len(key_tree) == 2:
                    (a, terminal) = key_tree
                else:
                    msg = "steiner dct keys are wrong."  # pragma: no cover
                    raise ValueError(msg)
                other_paths = [
                    pos for keyy, path in steiner_dct_update_second.items() if keyy != key_tree for pos in path[0][1:-1]
                ]
                other_paths += [
                    pos for keyy, path in steiner_dct_update_second.items() if keyy != key_tree for pos in path[1]
                ]
                if terminal in other_paths:
                    other_paths.remove(terminal)
                if path2[0] in other_paths:
                    other_paths.remove(path2[0])
                if terminal in other_paths:
                    other_paths.remove(terminal)
                g_temp_temp = g_temp.copy()
                g_temp_temp.remove_nodes_from(other_paths)
                for path_label, path in vdp_dict.items():
                    if isinstance(path_label, str):  # ruff:ignore[if-else-assignment-to-same-variable]
                        nodes_to_delete = path[1:]  # for idle move you need to delete more
                    else:
                        nodes_to_delete = path[1:-1]
                    for node in nodes_to_delete:
                        if node in g_temp_temp.nodes() and node not in path1 + path2:  # {terminal, path2[0]}:
                            g_temp_temp.remove_node(node)
                paths_lst_temp = []  # collect all paths from path1[1:-1] to new_terminal
                starts = None if key_tree[0] == "idle" else allowed_starts(key_tree, path1)
                for node_on_path in starts:
                    try:
                        path_temp = nx.dijkstra_path(g_temp_temp, node_on_path, terminal)
                        paths_lst_temp.append(path_temp)
                    except nx.NetworkXNoPath:
                        pass
                if paths_lst_temp:
                    path_terminal = min(paths_lst_temp, key=len)
                    if len(key_tree) == 3:
                        (a, b, terminal) = key_tree
                        new_key_tree = (a, b, terminal)
                    elif len(key_tree) == 2:
                        (a, terminal) = key_tree
                        new_key_tree = (a, terminal)
                    steiner_dct_update_second.pop(key_tree, None)
                    steiner_dct_update_second[new_key_tree] = [path1, path_terminal]
        if new_terminal is None:
            steiner_dct_update_second = steiner_dct_update
            g_temp_temp = g_temp.copy()
        return steiner_dct_update_second, g_temp_temp

    @staticmethod
    def replace_pos(lst: Sequence[Gate], old: pos, new: pos) -> Sequence[Gate]:
        """Helper function to replace pos values in lists.

        This is needed to update logical_pos etc. during the optimization.
        """
        result: list[Gate] = []
        for item in lst:
            if isinstance(item[0], tuple) and isinstance(item[1], tuple):  # cnot
                result.append(cast("tuple[pos, pos]", tuple(new if sub == old else sub for sub in item)))
            else:  # t
                assert isinstance(item[0], int)
                assert isinstance(item[1], int)
                result.append(new if item == old else item)
        return result

    def calculate_cost(
        self,
        metric: str,
        vdp_type: str,
        max_overlap: int | None,
        layers: list[Sequence[Gate]],
        logical_pos: list[pos],
        factory_times: dict[pos, int],
        layout: dict[int, pos],
    ) -> tuple[int, list[VdpDict] | None]:
        """Compute the cost of routing with the given metric."""
        cost = 0
        schedule = None  # only the "exact" metric produces one
        if metric == "crossing":
            cost = self.count_crossings(
                cast("list[Sequence[tuple[pos, pos]]]", layers), logical_pos
            )  # overwrite this in the upcoming loop
        elif metric == "exact":
            if vdp_type == "coarse":
                schedule, _ = self.find_total_vdp_layers_dyn(
                    layers,
                    logical_pos,
                    factory_times,
                    layout,
                )  # initially the self.logical pos can be used. later you need a logical_pos outside of self
            elif vdp_type == "fine":
                assert max_overlap is not None, "max_overlap is required for vdp_type='fine'."
                # In find_total_fine_grained_vdp_dyn, we clear these variables and rebuilt them, hence first saved
                saved = (
                    self.routes_by_layer,
                    self.overlap_graphs,
                    self.node_to_gates_by_layer,
                )
                self.routes_by_layer = defaultdict(dict)
                self.overlap_graphs = defaultdict(nx.Graph)
                self.node_to_gates_by_layer = defaultdict(lambda: defaultdict(set))
                try:
                    schedule, _ = self.find_total_fine_grained_vdp_dyn(
                        layers,
                        logical_pos,
                        factory_times,
                        max_overlap,
                        layout,
                        testing=False,
                    )
                finally:
                    (self.routes_by_layer, self.overlap_graphs, self.node_to_gates_by_layer) = saved
            else:
                msg = "Other vdp types are not implemented yet."
                raise NotImplementedError(msg)

            cost = len(schedule) if schedule is not None else lock_penalty
        else:
            msg = "Other metrics than crossing and exact not implemented yet."
            raise NotImplementedError(msg)
        return cost, schedule

    def run_annealing(
        self,
        next_layers: list[Sequence[Gate]],
        init_steiner_dct: SteinerType,
        max_iters: int,
        T_start: float,  # ruff:ignore[non-lowercase-parameter-name]
        T_end: float,  # ruff:ignore[non-lowercase-parameter-name]
        alpha: float,
        k_lookahead: int,
        radius: int,
        vdp_dict: VdpDict,
        layout: dict[int, pos],
        vdp_type: str = "coarse",
        fine_routes: dict[Gate, RouteInfo] | None = None,
        max_overlap: int | None = None,
    ) -> tuple[
        SteinerType | None,  # best_steiner
        int,  # best_cost
        list[VdpDict] | None,  # best_schedule
        list[tuple[int, list[Sequence[Gate]]]],  # cost_history
        dict[tuple[pos, ...], str],  # best_move_type_lst
        list[SteinerType],  # steiner_history
        list[nx.Graph],  # graph_history
    ]:
        """Plug together all previous methods to run annealing for k future layers.

        Args:
            next_layers: upcoming layers to draw into consideration
            init_steiner_dct: current steiner
            max_iters: max number of iterations of each simulated annealing
            T_start: start temperature of simulated annealing
            T_end: end temperature of simulated annealing
            alpha: factor to reduce temp
            k_lookahead: number of logical layers to draw into account
            radius: number of edges within which one can choose a new ancilla position
            vdp_dict: routing of current layer
            layout: layout.
            vdp_type: Either "coarse" or "fine".
            fine_routes: Committed fine-grained routes of the current layer. Required for `vdp_type="fine"`.
            max_overlap: Largest number of routes allowed in one overlap component. Required for `vdp_type="fine"`.

        Returns:
            best_steiner
            best_cost
            best_schedule
            cost_history
            best_move_type_lst
            steiner_history
            graph_history

        """
        factory_times_copy = self.factory_times.copy()
        if T_start < T_end:
            msg = "T_start must be larger than T_end"  # pragma: no cover
            raise ValueError(msg)
        if alpha >= 1.0 or alpha <= 0:
            msg = "alpha must be between 0 and 1"  # pragma: no cover
            raise ValueError(msg)

        self.logical_pos_temp: list[pos] = self.logical_pos.copy()
        cost, schedule = self.calculate_cost(
            self.metric,
            vdp_type,
            max_overlap,
            next_layers[:k_lookahead],
            self.logical_pos_temp,
            factory_times_copy,
            layout,
        )

        steiner_dct = init_steiner_dct.copy()
        best_steiner: SteinerType | None = steiner_dct
        best_cost = cost
        best_move_type_lst = {}
        layout.copy()
        best_schedule = schedule.copy() if self.metric == "exact" and schedule is not None else None
        # ! adapt the logical positions etc
        cost_history = [(cost, next_layers[:k_lookahead])]  # add initial cost to cost history
        steiner_history = []
        graph_history = []

        T = T_start  # ruff:ignore[non-lowercase-variable-in-function]
        for _ in range(max_iters):
            candidate, g_temp_temp = self.perturbation(steiner_dct, radius, vdp_dict)
            graph_history.append(g_temp_temp)
            # !NOT NEEDED ANYMORE
            if candidate is None:  # i.e. if no other element could be found
                warnings.warn(  # type: ignore[unreachable]
                    "No new neighborhood could be explored. Either you are stuck in a local minimum or simply used to manny iters",
                    stacklevel=2,
                )
                break  # early break

            # after the perturbation you have to update the logical pos, otherwise you will run into issues
            next_layers_copy = next_layers.copy()
            move_type_lst_temp: dict[tuple[pos, ...], str] = {}
            # compute the cost of the candidate
            # 1. change the position of the target/control to the ancilla spot for all paths (adapt next_layer)
            logical_pos_temp = self.logical_pos_temp.copy()
            layout_rev = {j: i for i, j in layout.items()}
            layout_mod = layout.copy()
            for key_candidate in candidate:
                if len(key_candidate) == 3:
                    (a, b, terminal) = key_candidate
                    # randomly choose whether we shift control to ancilla or target to ancilla
                    # randomly choose whether we shift control to ancilla or target to ancilla
                    if vdp_type == "coarse":
                        move_type = random.choice(["target", "control"])  # ruff:ignore[suspicious-non-cryptographic-random-usage]
                    # in fine-grained method, we don't have choice for the move type
                    elif vdp_type == "fine":
                        assert fine_routes is not None, "fine_routes is required for vdp_type='fine'."
                        ri = fine_routes[a, b]
                        fp = getattr(ri, "first_part", None)
                        move_type = "target" if fp == "control" else "control"
                    move_type_lst_temp.update({(a, b, terminal): move_type})

                    if move_type == "target":
                        for j, next_layer in enumerate(next_layers_copy):  # update all future layers
                            next_layers_copy[j] = self.replace_pos(next_layer, b, terminal)
                        # update temporary logical pos such that correct nodes are removed from g_temp in perturbation method
                        logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, b, terminal))
                        label = layout_rev[b]
                        layout_mod[label] = terminal
                    else:
                        for j, next_layer in enumerate(next_layers_copy):
                            next_layers_copy[j] = self.replace_pos(next_layer, a, terminal)
                        # update temporary logical pos such that correct nodes are removed from g_temp in perturbation method
                        logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, a, terminal))
                        label = layout_rev[a]
                        layout_mod[label] = terminal
                elif len(key_candidate) == 2:
                    (a, terminal) = key_candidate
                    # move type is fix, one can only move the "a"
                    move_type = "singlequbit"
                    move_type_lst_temp.update({(a, terminal): move_type})
                    # update layers
                    for j, next_layer in enumerate(next_layers_copy):
                        next_layers_copy[j] = self.replace_pos(next_layer, a, terminal)
                    logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, a, terminal))
                    label = layout_rev[a]
                    layout_mod[label] = terminal
                else:
                    msg = "Something wrong with keys of candidate tree"  # type: ignore[unreachable] # pragma: no cover
                    raise RuntimeError(msg)
            # 2. compute the crossing metric for next_layer
            layers_for_metric = next_layers_copy[:k_lookahead]
            candidate_cost, schedule = self.calculate_cost(
                self.metric, vdp_type, max_overlap, layers_for_metric, logical_pos_temp, factory_times_copy, layout_mod
            )

            # except ValueError:
            #    continue #skip if some config locks the qubits such that you cannot even evaluate count crossings
            delta = candidate_cost - cost
            if delta < 0 or random.random() < np.exp(-delta / T):  # ruff:ignore[suspicious-non-cryptographic-random-usage]
                steiner_dct, cost = candidate, candidate_cost
                if cost < best_cost:  # update the best cost
                    best_steiner, best_cost = steiner_dct.copy(), cost
                    best_move_type_lst = move_type_lst_temp.copy()
                    assert schedule is not None
                    best_schedule = schedule.copy()
                    layout_mod.copy()
                cost_history.append((cost, layers_for_metric))
            steiner_history.append(candidate)
            # cool
            T = max(T_end, T * alpha)  # ruff:ignore[non-lowercase-variable-in-function]

        # if there is no improvement possible at all, make sure you return a none best steiner
        if len(best_move_type_lst) == 0:
            best_steiner = None
            logger.info("No Steiner improvement possible in this layer.")
        else:
            logger.info("Steiner found for this layer.")

        logger.info("Final Temperature T = %.6e", T)

        return (
            best_steiner,
            best_cost,
            best_schedule,
            cost_history,
            best_move_type_lst,
            steiner_history,
            graph_history,
        )

    def reduce_steiner_moves(
        self,
        steiner_dct: SteinerType,
        move_type_lst: dict[tuple[pos, ...], str],
        next_layers: list[Sequence[Gate]],
        best_cost: int,
        k_lookahead: int,
        layout: dict[int, pos],
        vdp_type: str = "coarse",
        max_overlap: int | None = None,
    ) -> tuple[
        SteinerType,
        dict[tuple[pos, ...], str],
        list[VdpDict] | None,
    ]:  # steiner_reduced, move_type_lst_red, final_schedule
        """Given some tree solution, make sure that you effectively use as least movements as possible.

        This means, we go through small subsets of the tree solution and check at what point we reach the same optimized cost.
        This can scale horribly if you have too many trees in your solution.
        """
        factory_times_copy = self.factory_times.copy()
        flag = False
        best_dct_temp: SteinerType | None = None
        best_schedule = None
        for r in range(1, len(steiner_dct) + 1):
            for subset in itertools.combinations(steiner_dct.items(), r):
                # translate everything into the setup of the steiner_dct movement
                logical_pos_temp = self.logical_pos_temp.copy()
                dct_temp = {key: [path1, path2] for key, (path1, path2) in subset}  # allows different types of keys
                next_layers_copy = next_layers.copy()
                layout_mod = layout.copy()
                layout_rev = {j: i for i, j in layout.items()}
                for key_subset in dct_temp:
                    if len(key_subset) == 3:
                        (a, b, terminal) = key_subset
                    elif len(key_subset) == 2:
                        (a, terminal) = key_subset
                    else:
                        msg = "something wrong with subset steiner keys"  # type: ignore[unreachable] # pragma: no cover
                        raise RuntimeError(msg)

                    # randomly choose whether we shift control to ancilla or target to ancilla
                    move_type = move_type_lst[key_subset]
                    if move_type == "target":
                        for j, next_layer in enumerate(next_layers_copy):
                            next_layers_copy[j] = self.replace_pos(next_layer, b, terminal)
                        # update temporary logical pos such that correct nodes are removed from g_temp in perturbation method
                        logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, b, terminal))
                        label = layout_rev[b]
                        layout_mod[label] = terminal
                    elif move_type in {
                        "control",
                        "singlequbit",
                    }:  # we denote the control a and the singlequibt a, so this can be summarized
                        for j, next_layer in enumerate(next_layers_copy):
                            next_layers_copy[j] = self.replace_pos(next_layer, a, terminal)
                        # update temporary logical pos such that correct nodes are removed from g_temp in perturbation method
                        logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, a, terminal))
                        label = layout_rev[a]
                        layout_mod[label] = terminal
                    else:
                        msg = f"other move type than expected: {move_type}"  # pragma: no cover
                        raise RuntimeError(msg)
                # 2. compute the crossing metric for next_layer
                try:
                    candidate_cost, schedule = self.calculate_cost(
                        self.metric,
                        vdp_type,
                        max_overlap,
                        next_layers_copy[:k_lookahead],
                        logical_pos_temp,
                        factory_times_copy,
                        layout_mod,
                    )
                except ValueError:
                    continue

                if candidate_cost == best_cost:
                    flag = True
                    best_dct_temp = dct_temp
                    if self.metric == "exact":
                        assert schedule is not None
                        best_schedule = schedule.copy()
                    else:
                        best_schedule = None
                    break
            if flag:
                break

        if flag:
            assert best_dct_temp is not None
            assert best_schedule is not None
            steiner_reduced = best_dct_temp
            move_type_lst_red = {key: move_type_lst[key] for key in best_dct_temp}
            final_schedule = best_schedule.copy()
        else:  # return the inputs if nothing is found
            steiner_reduced = steiner_dct
            move_type_lst_red = move_type_lst
            final_schedule = None

        return steiner_reduced, move_type_lst_red, final_schedule

    def idle_move_back(
        self,
        schedule: Any,  # ruff:ignore[any-type]
        danger_qubits: dict[pos, int],
        available_gaps: list[pos],
        danger_qubits_temp: dict[pos, int],
        available_gaps_temp: list[pos],
        layout: dict[int, pos],
        layers: list[Sequence[Gate]],
        reduce_time_stamp: bool,
        jump_harvesting: bool,
        best_schedule: list[VdpDict] | None,
    ) -> tuple[
        Any,  # schedule
        dict[pos, int],  # danger_qubits
        list[pos],  # available gaps
        dict[int, pos],  # layout
        list[Sequence[Gate]],  # layers
    ]:
        """Subroutine of `optimize_layers` to move back qubits in dangerous positions asap."""
        # instead of adding another schedule_temp, take schedule[-1], adapt it and replace
        schedule_temp = schedule[-1].copy()
        flag_idle_move = False

        # distinguish between the cases with jump_harvest = True and False. If true, you need to check more than schedule[-1] but also the future layers from "best_schedule" which was retrieved during SA.
        # we want to avoid moves if the qubits are included in the k_lookahead layers since we want to guarantee that the routing computed for the metric in SA is the same as effectively used in k_lookahead layers to exploit the SA optimization fully without destroying stuff
        if jump_harvesting and best_schedule is None:
            msg = "If `jump_harvest = True` you need to give a best_schedule as input for idle_move_back!"  # pragma: no cover
            raise ValueError(msg)

        # !Try to move re-allocated qubits back into the left gaps (does not need to be the original position, in case some other gap is closer)
        danger_qubits_copy = danger_qubits.copy()
        logical_pos_temp = list(layout.values())
        next_layers_copy = layers.copy()
        layout_rev = {j: i for i, j in layout.items()}
        layout_mod = layout.copy()
        # filter the danger_qubits to those which are idling right now? to avoid useless runs
        flattened_vdp_dict_current = [item for pair in schedule_temp["vdp_dict"] for item in pair]
        if jump_harvesting:  # include the (remaining) k_lookahead layers for the current jump because we do not want to alter the stuff from SA for multiple k_lookahead
            assert best_schedule is not None
            for layer in best_schedule:
                for key in layer:
                    flattened_vdp_dict_current.extend((key[0], key[1]))

        danger_qubits_idling = {
            qubit: time for (qubit, time) in danger_qubits_copy.items() if qubit not in flattened_vdp_dict_current
        }
        danger_qubits_idling = {qubit: time for (qubit, time) in danger_qubits_idling.items() if time <= 0}
        idle_move_labels = []
        vdp_dict = schedule_temp["vdp_dict"]
        for danger_qubit in danger_qubits_idling:
            # go through gaps and take the one to which a path is available
            path_idle = None
            for gap in available_gaps:
                # skip the gap if it is currently occupied by some path
                flag_skip = False

                # create a graph copy where all already occupied ancillas from vdp_dict are removed
                g_copy = self.g.copy()
                initial_nodes = set(g_copy.nodes())
                if schedule_temp["steiner"] is not None:
                    for steiner in schedule_temp["steiner"].values():
                        for node in steiner[0]:
                            if node == gap:
                                flag_skip = True
                            if node != danger_qubit:  # and node != gap:
                                g_copy.remove_node(node)
                        for node in steiner[1]:
                            if node == gap:
                                flag_skip = True
                            if (
                                node in g_copy.nodes() and node != danger_qubit
                            ):  # and node != gap: #at least one node in steiner[1] is already in steiner[0]
                                g_copy.remove_node(node)
                for path in schedule_temp["vdp_dict"].values():
                    for node in path:
                        if node == gap:
                            flag_skip = True
                        if node in g_copy.nodes() and node != danger_qubit:  # and node != gap:
                            g_copy.remove_node(node)

                for post in layout_mod.values():
                    if (
                        post in g_copy.nodes() and post not in {danger_qubit, gap}
                    ):  # !just in case you find a bug, this was node != gap before, i dont know why this worked before i moved this into an own method
                        g_copy.remove_node(post)
                final_nodes = set(g_copy.nodes())
                initial_nodes - final_nodes

                if flag_skip:
                    continue

                path_idle = None
                try:
                    path_idle = nx.dijkstra_path(g_copy, gap, danger_qubit)
                except nx.NetworkXNoPath:
                    logger.info(f"No idling path back could be found for danger qubit {danger_qubit}")
                    continue
                assert path_idle is not None
                del danger_qubits_copy[danger_qubit]
                available_gaps.remove(gap)
                label_idle = f"idle_{danger_qubit}_to_{gap}"
                vdp_dict.update({label_idle: path_idle})
                idle_move_labels.append(label_idle)
                logical_pos_temp = cast(
                    "list[pos]",
                    self.replace_pos(logical_pos_temp, danger_qubit, gap),
                )
                for j, next_layer in enumerate(next_layers_copy):  # update all future layers
                    next_layers_copy[j] = self.replace_pos(next_layer, danger_qubit, gap)
                label = layout_rev[danger_qubit]
                layout_mod[label] = gap
                layout_rev = {j: i for i, j in layout_mod.items()}  # !update layout_rev
                flag_idle_move = True
                break  # because if path found you do not want to find another path to the same danger qubit

        # reduce the time stamp of danger_qubits_copy by 1
        if reduce_time_stamp:
            danger_qubits_copy = {qubit: time - 1 for (qubit, time) in danger_qubits_copy.items()}

        danger_qubits = danger_qubits_copy.copy()
        # add those danger qubits and empty spots which where added in this layer
        danger_qubits |= danger_qubits_temp
        available_gaps += available_gaps_temp

        # if an element appears both in danger_qubits and available_gaps, this hints to the case that a qubit in a danger position was moved again. hence delete the double elements
        shared_elements = set(danger_qubits.keys()) & set(available_gaps)
        danger_qubits = {qubit: time for (qubit, time) in danger_qubits.items() if qubit not in shared_elements}
        available_gaps = [x for x in available_gaps if x not in shared_elements]

        # !update terminal_pairs, logical_pos etc
        schedule_temp["vdp_dict"] = vdp_dict
        self.logical_pos = logical_pos_temp.copy()
        self.logical_pos_temp = logical_pos_temp.copy()
        schedule_temp["logical_pos"] = self.logical_pos.copy()
        schedule_temp["idle_move_label"] = idle_move_labels.copy()
        layers = next_layers_copy.copy()
        layout = layout_mod.copy()

        if flag_idle_move:
            schedule[-1] = schedule_temp.copy()

        return schedule, danger_qubits, available_gaps, layout, layers

    def optimize_layers(
        self,
        terminal_pairs: Sequence[Gate],
        layout: dict[int, pos],
        max_iters: int,
        T_start: float,  # ruff:ignore[non-lowercase-parameter-name]
        T_end: float,  # ruff:ignore[non-lowercase-parameter-name]
        alpha: float,
        radius: int,
        k_lookahead: int,
        steiner_init_type: str,
        jump_harvesting: bool,
        reduce_steiner: bool,
        idle_move_type: str,
        reduce_init_steiner: bool = False,
        vdp_type: str = "coarse",
        max_overlap: int | None = None,
        stimtest: bool = False,
        schedule_path: str | os.PathLike[str] | None = None,
    ) -> tuple[Any, list[tuple[int, Any]]]:
        """Optimize the positions in batches of size k_lookahead.

        This means we do the following:

        1. find an initial layer structure

        2. route the first layer, and push remainder into next layers

        3. run SA with k_lookahead layers (i.e. k layers are counted in the metric)

        4. move idling qubits back (in different points in time depending on `idle_move_type.`)
        Repeat this layer by layer.

        Args:
            terminal_pairs: Circuit of CNOT + T gates in terms of qubit positions `pos` on the lattice.
            layout: mapping between logical qubit labels `int` and their positions `pos` on the lattice.
            max_iters: Maximum  number of iterations per simulated annealing run
            T_start: Start temperature of each simulated annealing run
            T_end: End temperature of each simulated annealing run
            alpha: Factor by which the temperature is decreased per iteration in a simulated annealing run. T*alpha per iteration.
            radius: Radius in which the 3rd terminal of the tree can be randomly placed (radius in terms of edges on the macroscopic routing graph)
            k_lookahead: Number of logical lookahead layers on which the optimization is done per simulated annealing.
            steiner_init_type: recommended to use `full_random`. on_path_random: terminal placement on the routing path - or full_random: fully random placement on the macroscopic routing graph.
            jump_harvesting: Recommended to use True. False: Default sliding window method. True: 1 layer is used for steiner search of k future layers. but then you do not just iterate through EACH layer but you skip the k layers, because you do not want to destroy the optimization by optimizing too much!
            reduce_steiner: Recommended to use True. Decides whether the trees are reduced again (True), such that possibly useless movements are removed. Using False may reduce rutnime however.
            idle_move_type: Recommended to use `later`. asap: moving back is done as frequent as possible. this may destroy however structure of the predicted routing from the steiner search. later: means that moving back is only done when the steiner search is done. if a locking occurs, extra layers with moving back are necessary, but no moving back during the routing of the k_lookahead layers with jump_harvesting = True.
            reduce_init_steiner: Defaults to False and is recommended not to be changed.
            vdp_type: type of vdp subroutine used, default is coarse-grained.
            max_overlap: the threshold of the number of overlaps allowed in a single component in fine-grained method, None for coarse-grained method.
            stimtest: If True, at the end of the computation the schedule is sanity checked. Defaults to False but recommended to use.
            schedule_path: If given, the schedule computed so far is saved to this file with `pickle` after each step. Defaults to None, which saves no file.

        Returns:
            schedule and improvement_history.
        """
        if idle_move_type not in {"asap", "later"}:
            msg = "`move_idle_type` must be `asap` or `later`"  # pragma: no cover
            raise ValueError(msg)
        if vdp_type not in {"coarse", "fine"}:
            msg_0 = "`vdp_type` must be `coarse` or `fine`"
            raise ValueError(msg_0)

        fine_layer_idx = 0
        self.fine_allowed_junctions = None
        if vdp_type == "fine":
            # clear
            self.routes_by_layer.clear()
            self.overlap_graphs.clear()
            self.node_to_gates_by_layer.clear()

        schedule: Any = []

        available_gaps: list[pos] = []  # a list of gap positions which are free due to moves
        danger_qubits: dict[
            pos, int
        ] = {}  # a dict of current dangerous qubits and time label. after k layers they should be moved back again.
        improvement_history: list[tuple[int, Any]] = []

        # initialize a layering, but this will by dynamically adapted via pushing
        if self.use_dag:
            dag = dag_helper.terminal_pairs_into_dag(terminal_pairs, layout)
            layers = [dag_helper.extract_layer_from_dag(dag, layout, layer) for layer in range(len(list(dag.layers())))]
        else:
            layers = self.split_layer_terminal_pairs(terminal_pairs)
        if len(layers) == 1:
            msg = "Your choice of terminal pairs does not lead to multiple layers. This method is not suitable for your input."  # pragma: no cover
            raise RuntimeError(msg)
        # if some qubit is locked due to replacement, you will end up in an infinite loop here. make sure this does not happen
        no_progress_counter = 0
        it = -1
        while len(layers) != 0:
            flag_skip_steiner = False
            it += 1
            schedule_temp: dict[str, Any] = {
                "steiner": None,
                "vdp_dict": None,
                "move_type": None,
                "logical_pos": None,
                "layout": None,
                "cost_history": None,
                "idle_move_label": None,
                "fine_routes": None,
            }
            schedule_temp_for_later = schedule_temp.copy()
            # find vdp solution for the front layer (we adapt layers dynamically, meaning we delete stuff which is already routed)
            if vdp_type == "coarse":
                vdp_dict, terminal_pairs_remainder, self.factory_times = self.find_max_vdp_set(
                    layers[0], None, self.factory_times
                )
                fine_routes = None
            elif vdp_type == "fine":
                assert max_overlap is not None, "max_overlap is required for vdp_type='fine'."
                terminal_pairs_remainder = self.find_fine_grained_vdp(
                    fine_layer_idx,
                    layers[0],
                    None,
                    self.factory_times,
                    max_overlap,
                )
                fine_routes = dict(self.routes_by_layer[fine_layer_idx])
                vdp_dict = cast("VdpDict", {gate: list(ri.path) for gate, ri in fine_routes.items()})
                fine_layer_idx += 1

            schedule_temp["fine_routes"] = fine_routes
            logger.info(
                "Iteration %d: |vdp_dict|=%d, pushing |terminal_pairs_remainder|=%d, remaining |layers|=%d",
                it,
                len(vdp_dict),
                len(terminal_pairs_remainder),
                len(layers),
            )
            if len(vdp_dict) == 0:
                no_progress_counter += 1
            if no_progress_counter > self.t:
                warnings.warn(
                    "For more than t (=reset time) layers you could not route anything. Most likely a qubit you need got locked in.",
                    stacklevel=2,
                )
                return schedule, improvement_history
            if len(layers) == 1 and len(terminal_pairs_remainder) == 0:
                # no more steiner tree needed
                schedule_temp["vdp_dict"] = vdp_dict
                schedule_temp["logical_pos"] = self.logical_pos.copy()
                schedule_temp["layout"] = layout.copy()
                schedule.append(schedule_temp)
                _save_schedule(schedule, schedule_path)
                break
            # remove what is already routed from `layers` + push the remainder into the next layers
            if self.use_dag:
                layers, dag = dag_helper.push_remainder_into_layers_dag(
                    dag, terminal_pairs_remainder, layout, layers[0]
                )
            else:
                layers = self.push_remainder_into_layers(layers, terminal_pairs_remainder)

            # update factory times
            for key in self.factory_times:
                if self.factory_times[key] != 0:
                    self.factory_times[key] -= 1

            layout_before_moves = layout.copy()
            if idle_move_type == "later":
                # this does idle moves BEFORE we do the steiner search, i.e. later the metric and real routing will coincide.
                # if vdp_dict is empty, this also adds layers of pure idle moves to avoid getting stuck.
                reduce_time_stamp = True
                schedule_temp["vdp_dict"] = vdp_dict

                # if an element appears both in danger_qubits and available_gaps, this hints to the case that a qubit in a danger position was moved again. hence delete the double elements
                # this is done in idle_move_back, but needs to be done beforehand too
                shared_elements = set(danger_qubits.keys()) & set(available_gaps)
                danger_qubits = {qubit: time for (qubit, time) in danger_qubits.items() if qubit not in shared_elements}
                available_gaps = [x for x in available_gaps if x not in shared_elements]

                # do not overwrite schedule, because this idle move back is too early to easily directly overwrite schedule
                # extract important info from schedule_temp_temp into schedule_temp
                schedule_temp_temp, danger_qubits, available_gaps, layout, layers = self.idle_move_back(
                    [schedule_temp],
                    danger_qubits,
                    available_gaps,
                    {},
                    [],
                    layout,
                    layers,
                    reduce_time_stamp,
                    False,
                    None,
                )
                vdp_dict = schedule_temp_temp[-1]["vdp_dict"]
                assert len(schedule_temp_temp) == 1, "internal error if this is not right"
                schedule_temp = schedule_temp_temp[-1]

            # find optimal steiner tree(s) for current layer
            if reduce_init_steiner:
                steiner_dct = self.initialize_steiner(
                    vdp_dict, steiner_init_type, layers=layers, k_lookahead=k_lookahead, fine_routes=fine_routes
                )
                if len(steiner_dct) == 0:
                    best_steiner_init = None
                else:
                    (
                        best_steiner_init,
                        best_cost,
                        best_schedule,
                        cost_history,
                        move_type_lst,
                        _steiner_history,
                        _graph_history,
                    ) = self.run_annealing(
                        layers,
                        steiner_dct,
                        max_iters,
                        T_start,
                        T_end,
                        alpha,
                        k_lookahead,
                        radius=radius,
                        vdp_dict=cast("VdpDict", schedule_temp["vdp_dict"]),
                        layout=layout,
                        vdp_type=vdp_type,
                        fine_routes=fine_routes,
                        max_overlap=max_overlap,
                    )
                    # store improvement history
                    improvement_history.append((best_cost, cost_history[0]))
            else:
                steiner_dct = self.initialize_steiner(
                    vdp_dict, steiner_init_type, layers=None, k_lookahead=None, fine_routes=fine_routes
                )
                (
                    best_steiner_init,
                    best_cost,
                    best_schedule,
                    cost_history,
                    move_type_lst,
                    _steiner_history,
                    _graph_history,
                ) = self.run_annealing(
                    layers,
                    steiner_dct,
                    max_iters,
                    T_start,
                    T_end,
                    alpha,
                    k_lookahead,
                    radius=radius,
                    vdp_dict=cast("VdpDict", schedule_temp["vdp_dict"]),
                    layout=layout,
                    vdp_type=vdp_type,
                    fine_routes=fine_routes,
                    max_overlap=max_overlap,
                )
                # store improvement history
                improvement_history.append((best_cost, cost_history[0]))

            # do not use a steiner if the SA could not find a good best_steiner. then it is set to none
            if best_steiner_init is None:  # break earlier, similar to above
                schedule_temp["vdp_dict"] = vdp_dict
                schedule_temp["logical_pos"] = self.logical_pos.copy()
                schedule_temp["layout"] = layout_before_moves.copy()
                schedule.append(schedule_temp)
                _save_schedule(schedule, schedule_path)
                flag_skip_steiner = True

            if flag_skip_steiner is False:
                if reduce_steiner:
                    best_steiner, move_type_lst, best_schedule_temp = self.reduce_steiner_moves(
                        cast("SteinerType", best_steiner_init),
                        move_type_lst,
                        layers,
                        best_cost,
                        k_lookahead,
                        layout,
                        vdp_type,
                        max_overlap,
                    )
                    if best_steiner_init is not None:
                        if len(best_steiner) < len(best_steiner_init):
                            logger.info("Complexity of Steiner could be reduced.")
                        assert best_schedule_temp is not None
                        best_schedule = best_schedule_temp.copy()

                else:
                    best_steiner = cast("SteinerType", best_steiner_init)  # only rename

                # update the logical pos etc for the next iteration
                logical_pos_temp = self.logical_pos_temp.copy()
                layout_rev = {j: i for i, j in layout.items()}
                layout_mod = layout.copy()
                schedule_temp["layout"] = (
                    layout.copy()
                )  # add current layout, the adapted layout is for the next iteration.
                next_layers_copy = layers.copy()
                available_gaps_temp = []  # need temporary list, because you do not want to add it to the log already since you cannot move those newly added danger qubits in this current layer, you need to do it in the next
                danger_qubits_temp: dict[pos, int] = {}
                for key_tree in best_steiner:
                    if len(key_tree) == 3:
                        (a, b, terminal) = key_tree
                    elif len(key_tree) == 2:
                        (a, terminal) = key_tree
                    else:
                        msg = "something wrong with keys of best_steiner"  # type: ignore[unreachable] # pragma: no cover
                        raise RuntimeError(msg)

                    # update the available_gaps and danger_qubits (add and remove accordingly later)
                    move_type = move_type_lst[key_tree]
                    if terminal in available_gaps:  # if terminal is in available_gaps you need to remove it
                        available_gaps.remove(terminal)
                    elif not jump_harvesting:  # case distinction to make sure that not k-1=1-1=0 if lookahead=1
                        danger_qubits_temp.update({terminal: k_lookahead})
                    else:
                        danger_qubits_temp.update({terminal: k_lookahead - 1})

                    if move_type == "target":
                        for j, next_layer in enumerate(next_layers_copy):  # update all future layers
                            next_layers_copy[j] = self.replace_pos(next_layer, b, terminal)
                        # update temporary logical pos such that correct nodes are removed from g_temp in perturbation method
                        logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, b, terminal))
                        label = layout_rev[b]
                        layout_mod[label] = terminal
                        available_gaps_temp.append(b)
                    elif move_type in {"control", "singlequbit"}:
                        for j, next_layer in enumerate(next_layers_copy):
                            next_layers_copy[j] = self.replace_pos(next_layer, a, terminal)
                        # update temporary logical pos such that correct nodes are removed from g_temp in perturbation method
                        logical_pos_temp = cast("list[pos]", self.replace_pos(logical_pos_temp, a, terminal))
                        label = layout_rev[a]
                        layout_mod[label] = terminal
                        available_gaps_temp.append(a)
                    else:
                        msg = f"other move type than expected: {move_type}"  # pragma: no cover
                        raise RuntimeError(msg)
                self.logical_pos = logical_pos_temp.copy()
                self.logical_pos_temp = logical_pos_temp.copy()
                layers = next_layers_copy.copy()
                layout = layout_mod.copy()
                # add everything to solution
                schedule_temp["steiner"] = best_steiner
                schedule_temp["vdp_dict"] = vdp_dict
                schedule_temp["move_type"] = move_type_lst
                schedule_temp["logical_pos"] = self.logical_pos.copy()
                schedule_temp["cost_history"] = cost_history

                schedule.append(schedule_temp)
            else:
                danger_qubits_temp = {}  # trivial lists to avoid error below
                available_gaps_temp = []

            # attempt idle moving back if asap
            if idle_move_type == "asap":
                if not jump_harvesting:
                    reduce_time_stamp = True
                    schedule, danger_qubits, available_gaps, layout, layers = self.idle_move_back(
                        schedule,
                        danger_qubits,
                        available_gaps,
                        danger_qubits_temp,
                        available_gaps_temp,
                        layout,
                        layers,
                        reduce_time_stamp,
                        jump_harvesting,
                        None,
                    )
                elif jump_harvesting and flag_skip_steiner:  # type: ignore[redundant-expr]
                    reduce_time_stamp = True
                    schedule, danger_qubits, available_gaps, layout, layers = self.idle_move_back(
                        schedule,
                        danger_qubits,
                        available_gaps,
                        danger_qubits_temp,
                        available_gaps_temp,
                        layout,
                        layers,
                        reduce_time_stamp,
                        False,
                        None,
                    )  # because otherwise error
                elif jump_harvesting and not flag_skip_steiner:  # type: ignore[redundant-expr]
                    reduce_time_stamp = False
                    schedule, danger_qubits, available_gaps, layout, layers = self.idle_move_back(
                        schedule,
                        danger_qubits,
                        available_gaps,
                        danger_qubits_temp,
                        available_gaps_temp,
                        layout,
                        layers,
                        reduce_time_stamp,
                        jump_harvesting,
                        best_schedule,
                    )
                else:
                    msg = "Other combinations of jump_harvesting and flag_skip_steiner relevant???"  # type: ignore[unreachable] # pragma: no cover
                    raise RuntimeError(msg)
            elif idle_move_type == "later":
                # since the idle move is before the steiner search we do not need danger_qubits_temp actually, but needs to be added nevertheless.
                danger_qubits |= danger_qubits_temp.copy()
                available_gaps += available_gaps_temp.copy()

            _save_schedule(schedule, schedule_path)

            flag_finished = False
            layers_k = layers[:k_lookahead].copy()
            layers_after_k = layers[k_lookahead:].copy()
            if (
                jump_harvesting and best_steiner_init is not None and k_lookahead > 1
            ):  # if no best steiner found, just standard further iterations
                # route the next k_lookahead-1 layers without steiner optimization to "harvest" the full potential of previous optimization and without disturbing the previous optimization by new steiner moves
                # make the temp files empty because otherwise repetitive action which is superfluous
                available_gaps_temp = []
                danger_qubits_temp = {}
                if self.metric != "exact":
                    msg = "if `jump_harvesting=True` you also need to use the exact metric"  # pragma: no cover
                    raise ValueError(msg)
                # this is appears like a redundant routing step, but the routes from best_schedule will not necessarily fully coincide with the routing here, since idle_move_back can make it happen that routings can be shorter than in best_schedule
                flag_identical_schedules = True  # the schedules of best_schedule and the routing here can be the same. however, if there is some idle move it can happen that the routing here becomes better than in the computation of the metric
                vdp_dict_present_temp = []  # !DELETE THIS AGAIN ONLY FOR DEBUGGING

                # this routing is effectively redundant, but if idle_type = asap it is important to route again because the schedule can alter due to moves.
                # while len(best_schedule) > 1 : #1 not 0 because the very last layer should be used for a steiner opt again in next it
                if self.use_dag:
                    terminal_pairs_temp = []
                    for layer_temp in layers_k:
                        terminal_pairs_temp += layer_temp
                    dag_k = dag_helper.terminal_pairs_into_dag(terminal_pairs_temp, layout)
                while len(layers_k) > 1:  # loop based on layers_k because otherwise "asap" may run into skipped gates.
                    # initialize another schedule temp
                    schedule_temp = schedule_temp_for_later.copy()
                    # route
                    if vdp_type == "coarse":
                        vdp_dict, terminal_pairs_remainder, self.factory_times = self.find_max_vdp_set(
                            layers_k[0], self.logical_pos, self.factory_times
                        )
                        fine_routes = None
                    elif vdp_type == "fine":
                        assert max_overlap is not None, "max_overlap is required for vdp_type='fine'."
                        terminal_pairs_remainder = self.find_fine_grained_vdp(
                            fine_layer_idx,
                            layers_k[0],
                            None,
                            self.factory_times,
                            max_overlap,
                        )
                        fine_routes = dict(self.routes_by_layer[fine_layer_idx])
                        vdp_dict = cast("VdpDict", {gate: list(ri.path) for gate, ri in fine_routes.items()})
                        fine_layer_idx += 1

                    schedule_temp["fine_routes"] = fine_routes
                    if len(layers_k) == 1 and len(terminal_pairs_remainder) == 0:
                        # no further steps needed
                        schedule_temp["vdp_dict"] = vdp_dict
                        schedule_temp["logical_pos"] = self.logical_pos.copy()
                        schedule_temp["layout"] = layout.copy()
                        schedule.append(schedule_temp)
                        _save_schedule(schedule, schedule_path)
                        flag_finished = True
                        break

                    # update factory times
                    for key in self.factory_times:
                        if self.factory_times[key] != 0:
                            self.factory_times[key] -= 1

                    vdp_dict_present_temp.append(vdp_dict)
                    # check whether vdp_dict is equivalent to current best_schedule and remove it from best schedule
                    if (
                        flag_identical_schedules
                    ):  # only test as long as we expect identical schedules. this is not all the time the case.
                        assert best_schedule is not None
                        matching = True
                        for vdp_key in best_schedule[0]:
                            if vdp_key not in vdp_dict:
                                matching = False
                        if idle_move_type == "asap":  # if asap idle move type then there's no problem if matching wrong
                            del best_schedule[0]

                        elif idle_move_type == "later":
                            if matching:
                                del best_schedule[0]
                            else:
                                msg = "Mismatch between exact metric routing and real routing in jump harvest. If you do not care you should turn on `idle_move_type == asap`"  # pragma: no cover
                                raise RuntimeError(msg)

                    # push
                    if self.use_dag:
                        layers_k, dag_k = dag_helper.push_remainder_into_layers_dag(
                            dag_k, terminal_pairs_remainder, layout, layers_k[0]
                        )
                    else:
                        layers_k = self.push_remainder_into_layers(layers_k, terminal_pairs_remainder)

                    # update and add another schedule_temp
                    schedule_temp["vdp_dict"] = vdp_dict
                    schedule_temp["logical_pos"] = self.logical_pos.copy()  # redundant info
                    schedule_temp["layout"] = layout.copy()  # redundant info
                    schedule.append(schedule_temp)  # this schedule is adapted in case "asap"

                    # also try idle moves back
                    reduce_time_stamp = False
                    if idle_move_type == "asap":
                        schedule, danger_qubits, available_gaps, layout, layers_k = self.idle_move_back(
                            schedule,
                            danger_qubits,
                            available_gaps,
                            danger_qubits_temp,
                            available_gaps_temp,
                            layout,
                            layers_k,
                            reduce_time_stamp,
                            jump_harvesting,
                            best_schedule,
                        )
                        # what qubits where moved?
                        new_idle_moves = [
                            x for x in schedule[-1]["vdp_dict"] if isinstance(x, str) and x.startswith("idle")
                        ]
                        danger_gap_list: list[tuple[pos, pos]] = []
                        for label_idle in new_idle_moves:
                            parts = label_idle.split("_")
                            danger_qubit_str = parts[1]
                            gap_str = parts[3]
                            danger_qubit = tuple(map(int, danger_qubit_str.strip("()").split(",")))  # into tuple again
                            assert len(danger_qubit) == 2
                            gap = tuple(map(int, gap_str.strip("()").split(",")))
                            assert len(gap) == 2
                            danger_gap_list.append((danger_qubit, gap))
                        # also layers_after_k need to be updated if there was something moved back
                        for danger_qubit, gap in danger_gap_list:
                            for j, next_layer in enumerate(layers_after_k):  # update all future layers
                                layers_after_k[j] = self.replace_pos(next_layer, danger_qubit, gap)

                # update global layers here. with the terminal pairs remainder which was the last in the above loop
                layers = layers_k.copy() + layers_after_k.copy()

                # after adding, reinitialize the layers structure again from the dag
                # reinitialize dag here, because structure changed!!!
                if self.use_dag:
                    terminals_temp_for_reinit = []
                    for layer in layers:
                        terminals_temp_for_reinit += layer

                    dag = dag_helper.terminal_pairs_into_dag(terminals_temp_for_reinit, layout)
                    # also update layers
                    layers = []
                    for layer2 in range(len(list(dag.layers()))):
                        layers.append(dag_helper.extract_layer_from_dag(dag, layout, layer2))

                # reduce the teimstamps in dagner_qubits by k_lookahead (because initialized this way), but in the previous loop we avoided the stepwise reduction of the time labes
                danger_qubits = {qubit: time - k_lookahead + 1 for (qubit, time) in danger_qubits.items()}

            if flag_finished:
                break  # otherwise last layer may appear twice

            _save_schedule(schedule, schedule_path)

        if not tst.check_num_gates(terminal_pairs, schedule):
            warnings.warn(
                "The number of input gates and the routed gates in the schedule do NOT coincide!!", stacklevel=2
            )
        else:
            logger.info("Number of gates in schedule and initial terminal_pairs coincides (:")

        if stimtest:
            if tst.check_order_dyn_gates(terminal_pairs, schedule):
                logger.info("Stim test succeeded: Pushing gates does not cause trouble(:")
            else:
                warnings.warn("Stim test failed: Pushing gates causes trouble):", stacklevel=2)

        # test whether something overlapping
        if tst.check_path_on_logical(schedule):
            logger.info("No path/tree is placed on a logical pos. All good(:")

        # fine-grained test
        if vdp_type == "fine":
            # check that two-phase routing is valid
            if tst.check_phase_disjoint_fg(self.routes_by_layer):
                logger.info("No shared-phase nodes in any fine-grained layer - all good(:")
        # coarse-grained test
        elif vdp_type == "coarse":
            if tst.check_duplicate_nodes_per_layer(schedule):
                logger.info("No duplicates found in any layer of the schedule - hence all good(:")
            if tst.test_times_t_gates_opt(schedule, self.t, self.factory_pos):
                logger.info("All good with the reset times (:")

        return schedule, improvement_history
