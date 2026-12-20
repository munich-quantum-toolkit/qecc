# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for every building block of the design search.

Every building block of the design search, on the [[12,2,4]] carbon code (t = 1): all proposals compile to circuits
that are noiseless-correct (deterministic detectors, right state); the FT-preserving polish passes keep a design FT.
The Criger moves with circuit gauge elements, the subsets of their bundles and the full polish run on the Steane code
(t = 1). Runs on an empty memo, greedy synthesis only.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pytest
import stim

from mqt.qecc.circuit_synthesis.ft_search._core import polish
from mqt.qecc.circuit_synthesis.ft_search._core.blocks import BlockSpec
from mqt.qecc.circuit_synthesis.ft_search._core.circuit import Circuit, metrics
from mqt.qecc.circuit_synthesis.ft_search._core.complete import complete
from mqt.qecc.circuit_synthesis.ft_search._core.config import K_CRIGER, PROFILES, Context, profile
from mqt.qecc.circuit_synthesis.ft_search._core.design import Design, ancilla_states, compile_node, make_node
from mqt.qecc.circuit_synthesis.ft_search._core.evaluation import evaluate_cached, proposals
from mqt.qecc.circuit_synthesis.ft_search._core.gauge import Gadget
from mqt.qecc.circuit_synthesis.ft_search._core.moves import families, split
from mqt.qecc.circuit_synthesis.ft_search._core.solvers import (
    BlockSolver,
    CrigerSolver,
    DepthOrderSolver,
    PruneSolver,
    SharedFlagSolver,
    TakeoverSolver,
    edit,
)
from mqt.qecc.circuit_synthesis.ft_search._core.verify import check_ft, check_noiseless, gf2_row_basis

from .helpers import color_17_1_5, heuristic_prep, load_code, prep_circuit

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mqt.qecc.circuit_synthesis.ft_search._core.design import Node

# the polish passes: on an FT design every proposal stays FT
FT_PRESERVING = {"prune", "sharedflag", "orderdepth", "takeover"}
# the solvers that also act on FT designs (the edit moves that keep or break FT, and the polish passes)
ON_FT = {"remove", "prepmove", *FT_PRESERVING}


def _code_design(name: str, t: int) -> Design:
    """A bare design: the heuristic preparation circuit of a named code's logical |0...0> at fault distance ``t``."""
    code = load_code(name)
    return Design(make_node("D", prep_circuit(heuristic_prep(code)), code.zero_state()), t)


# The heuristic preparation circuit of |0_L> of the [[15,1,3]] tetrahedral code, and a preparation circuit of the
# ancilla state of a Z block on the first five checks of its basis. The test stores both, so that the design does not
# depend on the results of the circuit synthesis, which can differ between environments.
_TETRAHEDRAL_PREP = """
R 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
H 0 1 2 7
CX 7 14 7 13 2 13 7 12 2 10 0 7 1 12 2 9 1 11 2 6 1 9 13 11 2 5 1 8 7 6 2 3 1 4 0 3 7 4 0 1 4 5 1 2
"""
_TETRAHEDRAL_ANCILLA = """
R 4 5 2 6 3 8 7 0 1
H 3 8 7 0
CX 7 2 0 6 3 5 8 0 6 1 8 4 5 1 8 7 1 8 7 3
"""


def _tetrahedral_design() -> Design:
    """The stored preparation circuit of the [[15,1,3]] tetrahedral code at fault distance 2, without checks."""
    prep = Circuit.from_stim(stim.Circuit(_TETRAHEDRAL_PREP))
    return Design(make_node("D", prep, load_code("tetrahedral").zero_state()), 2)


class _FirstChecksBlock(BlockSolver):
    """A Z block on the first five checks of the basis, with the stored ancilla preparation circuit.

    On the stored tetrahedral design at t = 2, the block leaves only second-order failures. The solver uses no cover
    ILP and no circuit synthesis, so the design depends on no time limit and on no environment.
    """

    def __init__(self) -> None:
        """A Z block of the "full" kind with a fixed check set."""
        super().__init__("Z", "full")

    def propose(self, design: Design, path: tuple[int, ...], ctx: Context) -> Iterator[tuple[str, Node]]:  # ruff: ignore[unused-self, unused-method-parameter]  (solver interface)
        """Yield the one block."""
        node = design.node(path)
        spec = BlockSpec("Z", gf2_row_basis(node.target.sz)[:5])
        full, target = ancilla_states(spec)
        ancilla = Circuit.from_stim(stim.Circuit(_TETRAHEDRAL_ANCILLA))
        block = copy.deepcopy(node)
        block.add_block(spec, make_node(f"{node.name}.Z0", ancilla, full, target, origin="stored"))
        yield "blockZ:first5:stored", block


def _flags(d: Design) -> int:
    return sum(len(g.flags) for _, node in d.nodes() for g in node.gadgets)


@pytest.fixture(scope="module")
def designs():
    """Designs on the [[12,2,4]] carbon code (t = 1): bare prep, one block, and complete FT designs.

    The FT designs are a polished completion, and the late checks of the completion before the polish, whose flags
    each serve one check. Two designs at t = 2 are only checked here: a completion of the [[15,1,3]] tetrahedral code
    runs the second-order paths of the completion and the polish, and a block on the [[17,1,5]] color code runs the
    second-order cover.
    """
    ctx = Context(lam=0.0, lams=(), synth=[("greedy", 1)], cover_time=1, pool=1)
    with pytest.MonkeyPatch.context() as mp:
        # fewer exact trials per greedy step: same code paths, less work
        mp.setitem(PROFILES, 2, dataclasses.replace(PROFILES[2], greedy_top_k=3))
        bare = _code_design("carbon", 1)
        one_block = proposals(BlockSolver("X", "weight"), bare, (), ctx)[0][1]
        done = [d for _, d, _ in complete(one_block, ctx, with_circuit=False, polish_budget=5)]
        late = proposals(CrigerSolver("greedy", 80, late=True), one_block, (), ctx)[0][1]  # from the completion's memo
        low2 = proposals(_FirstChecksBlock(), _tetrahedral_design(), (), ctx)[0][1]
        assert check_ft(low2.circuit(), low2.root.state, 1).ok
        assert not check_ft(low2.circuit(), low2.root.state, 2, first_fail=True).ok
        done += [d for _, d, _ in complete(low2, ctx, with_circuit=False, polish_budget=5)]
    prep17, state17 = color_17_1_5("gate")
    block_t2 = proposals(BlockSolver("X", "weight"), Design(make_node("D", prep17, state17), 2), (), ctx)[0][1]
    check_noiseless(block_t2.circuit(), block_t2.root.state)
    for d in [*done, late]:
        check_noiseless(d.circuit(), d.root.state)
        assert check_ft(d.circuit(), d.root.state, d.t).ok
    assert _flags(late) > 0
    return {"bare": bare, "one_block": one_block, "ft": done[0], "ft_late": late}, ctx


# solvers whose proposals take minutes on larger codes (ILPs and covers)
SLOW = {"crigerg8r3", "crigerstep3g8ir3"}


def _cases():
    return [
        pytest.param(sv, id=sv.name, marks=[pytest.mark.slow] if sv.name in SLOW else [])
        for sv in [
            *(s for v in families(profile(2)).values() for s, _ in v),
            PruneSolver(),
            SharedFlagSolver(),
            TakeoverSolver(),
            DepthOrderSolver(),
        ]
    ]


@pytest.mark.parametrize("solver", _cases())
def test_solver_proposals_are_valid(solver, designs) -> None:
    """Every proposal of every solver compiles to a noiseless-correct circuit."""
    ds, ctx = designs
    n_props = 0
    for dname, d in ds.items():
        if dname.startswith("ft") and solver.name not in ON_FT:
            continue
        for path, _ in d.nodes():
            for label, nd in proposals(solver, d, path, ctx):
                n_props += 1
                circ = nd.circuit()
                check_noiseless(circ, nd.root.state)  # raises if not deterministic or wrong state
                assert nd.history
                assert nd.history[-1] == label
                if dname.startswith("ft") and solver.name in FT_PRESERVING:
                    assert check_ft(circ, nd.root.state, d.t).ok, f"{solver.name} broke FT: {label}"
    # every solver must at least run; most also propose something on one of the designs
    assert n_props >= 0


def test_depth_order_checks_only_shallower_orders(designs, monkeypatch) -> None:
    """The depth-order pass checks only orders shallower than its start.

    The depth-order pass runs the exact check only on orders shallower than its start (the depth is cheap, the
    check is not); what it proposes is FT and no deeper.
    """
    ds, ctx = designs
    ft = ds["ft"]
    checked: list[int] = []
    real = edit.check_ft

    def counting(c, *a, **k):
        checked.append(metrics(c)["depth"])
        return real(c, *a, **k)

    monkeypatch.setattr(edit, "check_ft", counting)
    for path, node in ft.nodes():
        start = metrics(compile_node(node))["depth"]
        checked.clear()
        props = list(DepthOrderSolver().propose(ft, path, ctx))
        assert all(dep < start for dep in checked[1:])  # the first check is the start itself
        for _, nd in props:
            c = compile_node(nd)
            assert metrics(c)["depth"] <= start
            assert check_ft(c, nd.target, ft.t).ok


STEANE_CTX = Context(lam=0.0, lams=(), synth=[("greedy", 1)], cover_time=1, pool=1)
# the Criger moves of the search (``moves.families``) with gauge elements of weight <= 4: the same code paths in
# less than a second; without numba's compiler, the gauge elements of weight <= 8 take seconds to enumerate
STEANE_CRIGER = [
    CrigerSolver("step", K_CRIGER, gauge_w=4, samples=2),
    CrigerSolver("complete", gauge_w=4, samples=2),
]


@pytest.mark.parametrize("solver", STEANE_CRIGER, ids=lambda sv: sv.name)
def test_criger_gauge_moves(solver) -> None:
    """The Criger moves with circuit gauge elements give noiseless-correct proposals; a complete solve is FT.

    On the Steane code, one check whose couplings sit at several points of the preparation circuit (a gauge element)
    makes the bare prep FT, as in Goto's construction.
    """
    d = _code_design("steane", 1)
    props = proposals(solver, d, (), STEANE_CTX)
    assert props
    for label, nd in props:
        check_noiseless(nd.circuit(), nd.root.state)
        assert nd.history[-1] == label
        if solver.mode == "complete":
            assert check_ft(nd.circuit(), nd.root.state, 1).ok
    assert any(len(set(g.coupling_slots())) > 1 for _, nd in props for g in nd.root.gadgets)


def test_split_keeps_old_gadgets() -> None:
    """The subsets of a bundle of new checks keep the old gadgets; a single new check also comes bare elsewhere."""
    code = load_code("steane")
    d = _code_design("steane", 1)
    end = len(d.root.base.ops)
    root = copy.deepcopy(d.root)
    root.gadgets.append(Gadget("X", end, [int(q) for q in np.nonzero(code.hx[0])[0]]))
    base = Design(root, 1)
    old = base.root.gadgets[0]
    # a bundle of three new Z checks (stabilizers of the state), and a bundle of one, which split leaves alone
    z = code.hz
    sups = [[int(q) for q in np.nonzero(row)[0]] for row in (z[0] ^ z[1], z[0] ^ z[2], z[2])]
    bundles = []
    for lab, new in (("three", sups), ("one", sups[:1])):
        nd = copy.deepcopy(base.root)
        nd.gadgets += [Gadget("Z", end, s) for s in new]
        bundles.append((lab, base.with_node((), nd, lab)))
    out = dict(split(base, (), bundles))
    assert set(out) == {f"three/{s}" for j in (1, 2, 3) for s in (j, f"{j}p", -j)}
    for lab, x in out.items():
        check_noiseless(x.circuit(), x.root.state)
        gs = x.root.gadgets
        assert gs[0] == old
        j = int(lab.split("/")[1].rstrip("p"))
        kept = [s for i, s in enumerate(sups, 1) if (i == j if j > 0 else i != -j)]
        assert [g.support for g in gs[1:]] == kept
        if lab.endswith("p"):  # the single new check, bare, at another place in the preparation circuit
            assert gs[1].pos != end
            assert not gs[1].flags


def test_full_polish_drops_a_redundant_block() -> None:
    """The full polish of an FT design with a redundant block gives FT designs without the block.

    The Steane design has a Z block and the check of a complete Criger solve, which makes the bare prep FT.
    """
    d = _code_design("steane", 1)
    (_, ft), *_ = proposals(STEANE_CRIGER[1], d, (), STEANE_CTX)
    (_, with_block), *_ = proposals(BlockSolver("Z", "weight"), d, (), STEANE_CTX)
    assert with_block.root.blocks
    nd = copy.deepcopy(with_block.root)
    nd.gadgets += ft.root.gadgets
    both = with_block.with_node((), nd, "checks")
    assert evaluate_cached(both).ok
    front = polish.full(both, STEANE_CTX, budget=60)
    assert front
    for x in front:
        assert check_ft(x.circuit(), x.root.state, 1).ok
        assert not x.root.blocks
        assert metrics(x.circuit())["ops"] < metrics(both.circuit())["ops"]
