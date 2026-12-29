# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Construct lifted and bias-tailored hypergraph product codes from protographs.

This module adapts the implementation from
https://github.com/quantumgizmos/bias_tailored_qldpc/blob/0f0b1e13e6ae8248b7d1be89f7e54a49f013060c/lifted_hgp.py.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ldpc.protograph as pt
import numpy as np
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from numpy.typing import NDArray


class LiftedHgp:
    """Lifted Hypergraph Product code."""

    def __init__(
        self,
        lift_parameter: int,
        a: pt.array,
        b: pt.array | None = None,
    ) -> None:
        """Generate the lifted hypergraph product of the protographs a and b."""
        self.a = a
        self.b = a if b is None else b
        self.a_m, self.a_n = self.a.shape
        self.b_m, self.b_n = self.b.shape

        self.hx1_proto = np.kron(self.a, pt.identity(self.b_n))
        self.hx2_proto = np.kron(pt.identity(self.a_m), self.b.T)
        self.hx_proto = pt.hstack([self.hx1_proto, self.hx2_proto])

        self.hz1_proto = np.kron(pt.identity(self.a_n), self.b)
        self.hz2_proto = np.kron(self.a.T, pt.identity(self.b_m))
        self.hz_proto = pt.hstack([self.hz1_proto, self.hz2_proto])

        self.lift_parameter = lift_parameter

        self.hx = csr_matrix(self.hx_proto.to_binary(lift_parameter), dtype=np.uint8)
        self.hz = csr_matrix(self.hz_proto.to_binary(lift_parameter), dtype=np.uint8)

    @property
    def protograph(self) -> pt.array:
        """The protograph of the lifted hypergraph product."""
        px = pt.vstack([pt.zeros(self.hz_proto.shape), self.hx_proto])
        pz = pt.vstack([self.hz_proto, pt.zeros(self.hx_proto.shape)])
        return pt.hstack([px, pz])

    @property
    def hx1(self) -> NDArray[np.int_]:
        """The first horizontal protograph of the lifted hypergraph product."""
        return self.hx1_proto.to_binary(self.lift_parameter)

    @property
    def hx2(self) -> NDArray[np.int_]:
        """The second horizontal protograph of the lifted hypergraph product."""
        return self.hx2_proto.to_binary(self.lift_parameter)

    @property
    def hz1(self) -> NDArray[np.int_]:
        """The first vertical protograph of the lifted hypergraph product."""
        return self.hz1_proto.to_binary(self.lift_parameter)

    @property
    def hz2(self) -> NDArray[np.int_]:
        """The second vertical protograph of the lifted hypergraph product."""
        return self.hz2_proto.to_binary(self.lift_parameter)


class BiasTailoredLiftedProduct:
    """Generate the bias-tailored lifted hypergraph product of the protographs a and b."""

    def __init__(
        self,
        lift_parameter: int,
        a: pt.array,
        b: pt.array | None = None,
    ) -> None:
        """Generate the bias-tailored lifted hypergraph product of the protographs a and b."""
        lhgp = LiftedHgp(lift_parameter, a, b)

        # Hadamard rotation
        temp1 = pt.hstack([pt.zeros(lhgp.hx1_proto.shape), lhgp.hz2_proto])
        temp2 = pt.hstack([lhgp.hx1_proto, pt.zeros(lhgp.hz2_proto.shape)])
        self.hx_proto = pt.vstack([temp1, temp2])
        temp1 = pt.hstack([lhgp.hz1_proto, pt.zeros(lhgp.hx2_proto.shape)])
        temp2 = pt.hstack([pt.zeros(lhgp.hz1_proto.shape), lhgp.hx2_proto])
        self.hz_proto = pt.vstack([temp1, temp2])

        self.hx = csr_matrix(self.hx_proto.to_binary(lift_parameter), dtype=np.uint8)
        self.hz = csr_matrix(self.hz_proto.to_binary(lift_parameter), dtype=np.uint8)

    @property
    def protograph(self) -> pt.array:
        """The protograph of the lifted hypergraph product."""
        px = pt.vstack([pt.zeros(self.hz_proto.shape), self.hx_proto])
        pz = pt.vstack([self.hz_proto, pt.zeros(self.hx_proto.shape)])
        return pt.hstack([px, pz])
