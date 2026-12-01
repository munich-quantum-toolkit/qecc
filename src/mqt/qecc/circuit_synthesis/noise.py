# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Classes and functions for constructing noisy circuits."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from stim import Circuit, CircuitInstruction

from .circuit_utils import (
    _is_annotation,
    _tag_kwargs,
    _target_group_instruction,
    collect_circuit_layers,
    get_stim_qubit_values,
)
from .definitions import STIM_MEASUREMENTS, STIM_RESETS, STIM_SQGS, STIM_TQGS

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Iterable


class NoiseModel:
    """Class representing a noise model for a quantum circuit."""

    def __init__(self, ideal_qubits: set[int] | None = None) -> None:
        """Initialize the noise model.

        Args:
           ideal_qubits: Set of qubit indices that are ideal (not subject to noise).
        """
        self.ideal_qubits = ideal_qubits or set()

    def _apply_noise(self, circ: Circuit, op: str, targets: list[int], p: float) -> None:
        """Apply noise to the circuit only if the targets are not ideal qubits.

        If any of the targets are in the set of ideal qubits, the noise operation is not applied to those targets.

        Args:
           circ: The circuit to which the noise is applied.
           op: The noise operation (e.g., "DEPOLARIZE1").
           targets: List of qubit indices to apply the noise to.
           p: Probability of the noise operation.
        """
        assert targets, "Targets cannot be empty."

        any_ideal = any(t in self.ideal_qubits for t in targets)
        if not any_ideal:
            circ.append_operation(op, targets, p)

    def apply(self, circ: Circuit) -> Circuit:
        """Apply the noise model to a quantum circuit."""
        raise NotImplementedError


class ComposedNoiseModel(NoiseModel):
    """Noise model composed of multiple other noise models."""

    def __init__(self, models: Iterable[NoiseModel], ideal_qubits: set[int] | None = None) -> None:
        """Initialize the noise model.

        Args:
           models: The noise models to compose.
           ideal_qubits: Set of qubit indices that are ideal (not subject to noise).
        """
        super().__init__(ideal_qubits)
        self.models = list(models)

    def add_model(self, model: NoiseModel) -> None:
        """Add noise model to models."""
        self.models.append(model)

    def apply(self, circ: Circuit) -> Circuit:
        """Apply the noise model to a quantum circuit."""
        noisy_circ = circ.copy()
        for model in self.models:
            noisy_circ = model.apply(noisy_circ)
        return noisy_circ


class CircuitLevelNoise(NoiseModel):
    """Class representing circuit-level noise.

    The following noise model is applied to the circuit:
        - Qubit initialization flips with probability p_init (depolaring noise after initialization).
        - Measurements flip with probability p_meas (depolarizing noise before measuring).
        - Single-qubit gates are subject to depolarizing noise of strength p_sqg.
        - Two-qubit gates are subject to depolarizing noise of strength p_tqg.

    On a noisy qubit, p_meas replaces the flip probability that a measurement already has. On an ideal qubit, the
    measurement stays unchanged. Pauli product measurements (MPP), noise channels and annotations stay unchanged.
    """

    def __init__(
        self, p_tqg: float, p_sqg: float, p_meas: float, p_init: float, ideal_qubits: set[int] | None = None
    ) -> None:
        """Initialize the circuit-level noise model.

        Args:
            p_tqg: Probability of depolarizing noise for two-qubit gates.
            p_sqg: Probability of depolarizing noise for single-qubit gates.
            p_meas: Probability of depolarizing noise for measurements.
            p_init: Probability of depolarizing noise after initialization.
            ideal_qubits: Set of qubit indices that are ideal (not subject to noise).
        """
        super().__init__(ideal_qubits)
        self.p_tqg = p_tqg
        self.p_sqg = p_sqg
        self.p_meas = p_meas
        self.p_init = p_init

    def apply(self, circ: Circuit) -> Circuit:
        """Apply the noise model to a stim circuit."""
        noisy_circ = Circuit()

        for op in circ:
            name = op.name
            if name in STIM_SQGS:
                assert isinstance(op, CircuitInstruction)
                for targets in op.target_groups():
                    noisy_circ.append(CircuitInstruction(name, targets, op.gate_args_copy(), **_tag_kwargs(op)))
                    qubits = [target.qubit_value for target in targets]
                    assert all(qubit is not None for qubit in qubits)
                    self._apply_noise(noisy_circ, "DEPOLARIZE1", cast("list[int]", qubits), self.p_sqg)

            elif name in STIM_RESETS:
                assert isinstance(op, CircuitInstruction)
                for targets in op.target_groups():
                    noisy_circ.append(CircuitInstruction(name, targets, op.gate_args_copy(), **_tag_kwargs(op)))
                    qubits = [target.qubit_value for target in targets]
                    assert all(qubit is not None for qubit in qubits)
                    self._apply_noise(noisy_circ, "DEPOLARIZE1", cast("list[int]", qubits), self.p_init)

            elif name in STIM_TQGS:
                assert isinstance(op, CircuitInstruction)
                for targets in (
                    op.target_groups()
                ):  # errors might propagate so we have to apply noise to every target group individually
                    noisy_circ.append(CircuitInstruction(name, targets, op.gate_args_copy(), **_tag_kwargs(op)))
                    qubits = [target.qubit_value for target in targets]
                    assert all(qubit is not None for qubit in qubits)
                    self._apply_noise(noisy_circ, "DEPOLARIZE2", cast("list[int]", qubits), self.p_tqg)

            elif name in STIM_MEASUREMENTS:
                assert isinstance(op, CircuitInstruction)
                args = op.gate_args_copy()
                for targets in op.target_groups():
                    if not any(t in self.ideal_qubits for t in [trgt.qubit_value for trgt in targets]):
                        noisy_circ.append(CircuitInstruction(name, targets, [self.p_meas], **_tag_kwargs(op)))
                    else:
                        noisy_circ.append(CircuitInstruction(name, targets, args, **_tag_kwargs(op)))
            else:
                noisy_circ.append_operation(op)
        return noisy_circ


class CircuitLevelNoiseIdlingParallel(CircuitLevelNoise):
    """Class representing circuit-level noise with idling qubits and parallel gates.

    A qubit is considered idle if it is not involved in any gate operation at a given time step.

    The following noise model is applied to the circuit:
        - Qubit initialization flips with probability p_init (depolaring noise after initialization).
        - Measurements flip with probability p_meas (depolarizing noise before measuring).
        - Single-qubit gates are subject to depolarizing noise of strength p_sqg.
        - Two-qubit gates are subject to depolarizing noise of strength p_tqg.
        - Idling qubits are subject to depolarizing noise of strength p_idle.
    """

    def __init__(
        self,
        p_tqg: float,
        p_sqg: float,
        p_meas: float,
        p_init: float,
        p_idle: float,
        resets_alap: bool = False,
        ideal_qubits: set[int] | None = None,
    ) -> None:
        """Initialize the circuit-level noise model.

        Args:
            p_tqg: Probability of depolarizing noise for two-qubit gates.
            p_sqg: Probability of depolarizing noise for single-qubit gates.
            p_meas: Probability of depolarizing noise for measurements.
            p_init: Probability of depolarizing noise after initialization.
            p_idle: Probability of depolarizing noise for idling qubits.
            resets_alap: If True, resets are applied as late as possible, i.e. just before the first gate where the qubit is used (ALAP).
            ideal_qubits: Set of qubit indices that are ideal (not subject to noise).
        """
        super().__init__(p_tqg, p_sqg, p_meas, p_init, ideal_qubits)
        self.resets_alap = resets_alap
        self.p_idle = p_idle

    def apply(self, circ: Circuit) -> Circuit:
        """Apply the noise model to a stim circuit.

        Raises:
            ValueError: If the circuit has an instruction that does not act on qubits only, for example ``DETECTOR``.
                The layering moves instructions, so such an instruction would change its meaning.
                Add annotations after applying the noise, or use :class:`CircuitLevelNoiseIdlingSequential`.
        """
        layers = collect_circuit_layers(circ)

        if self.resets_alap:
            return _add_idling_noise_to_layers_alap(layers, self, self.p_idle, circ.num_qubits)
        return _add_idling_noise_to_layers_asap(layers, self, self.p_idle, circ.num_qubits)


class CircuitLevelNoiseIdlingSequential(CircuitLevelNoise):
    """Class representing circuit-level noise with idling qubits and sequential gates.

    A qubit is considered idle if it is not involved in any gate operation at a given time step.
    Since gates are executed sequentially, most qubits are subject to idle noise when a gate is executed.

    The following noise model is applied to the circuit:
        - Qubit initialization flips with probability p_init (depolaring noise after initialization).
        - Measurements flip with probability p_meas (depolarizing noise before measuring).
        - Single-qubit gates are subject to depolarizing noise of strength p_sqg.
        - Two-qubit gates are subject to depolarizing noise of strength p_tqg.
        - Idling qubits are subject to depolarizing noise of strength p_idle.
    """

    def __init__(
        self,
        p_tqg: float,
        p_sqg: float,
        p_meas: float,
        p_init: float,
        p_idle: float,
        resets_alap: bool = False,
        ideal_qubits: set[int] | None = None,
    ) -> None:
        """Initialize the circuit-level noise model.

        Args:
            p_tqg: Probability of depolarizing noise for two-qubit gates.
            p_sqg: Probability of depolarizing noise for single-qubit gates.
            p_meas: Probability of depolarizing noise for measurements.
            p_init: Probability of depolarizing noise after initialization.
            p_idle: Probability of depolarizing noise for idling qubits.
            resets_alap: If True, resets are applied as late as possible, i.e. just before the first gate where the qubit is used (ALAP).
            ideal_qubits: Set of qubit indices that are ideal (not subject to noise).
        """
        super().__init__(p_tqg, p_sqg, p_meas, p_init, ideal_qubits)
        self.resets_alap = resets_alap
        self.p_idle = p_idle

    def apply(self, circ: Circuit) -> Circuit:
        """Apply the noise model to a stim circuit.

        The gates keep their order, so annotations such as ``DETECTOR`` stay where they are and get no noise.

        Raises:
            ValueError: If the circuit has a ``REPEAT`` block.
        """
        layers = []

        for op in circ:
            if op.name == "REPEAT":
                msg = "CircuitLevelNoiseIdlingSequential does not support REPEAT blocks."
                raise ValueError(msg)
            assert isinstance(op, CircuitInstruction)
            if op.name == "TICK":
                continue
            if _is_annotation(op):
                layer_circ = Circuit()
                layer_circ.append(op)
                layers.append(layer_circ)
                continue
            for grp in op.target_groups():
                layer_circ = Circuit()
                layer_circ.append(_target_group_instruction(op, grp))
                layers.append(layer_circ)

        if self.resets_alap:
            return _add_idling_noise_to_layers_alap(layers, self, self.p_idle, circ.num_qubits)
        return _add_idling_noise_to_layers_asap(layers, self, self.p_idle, circ.num_qubits)


def _add_idling_noise_to_layers_alap(
    layers: list[Circuit], noise: CircuitLevelNoise, p_idle: float, n_qubits: int
) -> Circuit:
    noisy_circ = Circuit()

    initialized_qubits: set[int] = set()
    uninitialized_qubits = set(range(n_qubits))

    for layer in layers:
        if _is_annotation_layer(layer):
            noisy_circ += layer
            continue
        idling = _get_idle_qubits_layer(layer, n_qubits) - uninitialized_qubits
        non_idling = _get_non_idle_qubits_layer(layer)
        resets = _get_reset_qubits_layer(layer)

        non_idling_non_resets = non_idling - resets
        noisy_layer = CircuitLevelNoise.apply(noise, layer)  # apply regular noise

        uninitialized_qubits -= non_idling_non_resets
        initialized_qubits = initialized_qubits.union(non_idling_non_resets)

        for q in sorted(idling - noise.ideal_qubits):
            noisy_layer.append_operation("DEPOLARIZE1", q, p_idle)

        noisy_circ += noisy_layer
    return noisy_circ


def _add_idling_noise_to_layers_asap(
    layers: list[Circuit], noise: CircuitLevelNoise, p_idle: float, n_qubits: int
) -> Circuit:
    noisy_circ = Circuit()

    uninitialized_qubits = set(range(n_qubits))

    for layer in layers:
        if _is_annotation_layer(layer):
            noisy_circ += layer
            continue
        idling = _get_idle_qubits_layer(layer, n_qubits) - uninitialized_qubits
        non_idling = _get_non_idle_qubits_layer(layer)

        noisy_layer = CircuitLevelNoise.apply(noise, layer)  # apply regular noise

        uninitialized_qubits -= non_idling

        for q in sorted(idling - noise.ideal_qubits):
            noisy_layer.append_operation("DEPOLARIZE1", q, p_idle)

        noisy_circ += noisy_layer
    return noisy_circ


def _is_annotation_layer(circ: Circuit) -> bool:
    """Return True if the layer consists of one annotation, which gets no noise and takes no time."""
    return len(circ) == 1 and isinstance(circ[0], CircuitInstruction) and _is_annotation(circ[0])


def _get_reset_qubits_layer(circ: Circuit) -> set[int]:
    """Get the list of reset qubits in the current layer of the circuit."""
    resets = set()
    for instr in circ:
        if instr.name in STIM_RESETS:
            resets.update(get_stim_qubit_values(instr))
    return resets


def _get_non_idle_qubits_layer(circ: Circuit) -> set[int]:
    qubits = set()
    for instr in circ:
        qubits.update(get_stim_qubit_values(instr))
    return qubits


def _get_idle_qubits_layer(circ: Circuit, n_qubits: int) -> set[int]:
    """Get the list of idle qubits in the current layer of the circuit."""
    non_idle = _get_non_idle_qubits_layer(circ)
    return set(range(n_qubits)) - non_idle
