# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Utility methods for circuits."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from stim import (
    Circuit,
    CircuitInstruction,
    CircuitRepeatBlock,
    GateTarget,
    gate_data,
    target_combiner,
    target_inv,
    target_x,
    target_y,
    target_z,
)

from .definitions import STIM_MEASUREMENTS

if TYPE_CHECKING:
    from qiskit.circuit import QuantumCircuit


def get_stim_qubit_values(operation: CircuitInstruction | CircuitRepeatBlock) -> list[int]:
    """Get the qubit values from a stim operation.

    The combiners of a Pauli product measurement (``MPP``) refer to no qubit, so they are skipped.

    Raises:
        ValueError: If a target is neither a qubit nor a combiner, for example a measurement record.
    """
    if isinstance(operation, CircuitRepeatBlock):
        raise NotImplementedError

    qubits = [target.qubit_value for target in operation.targets_copy() if not target.is_combiner]
    if any(qubit is None for qubit in qubits):
        msg = f"The targets of {operation.name} are not all qubits, for example measurement records."
        raise ValueError(msg)
    return cast("list[int]", qubits)


# Instructions whose target groups are Pauli products: the factors of one group act together.
_PAULI_PRODUCT_INSTRUCTIONS = {"MPP", "SPP", "SPP_DAG"}


def _target_group_instruction(operation: CircuitInstruction, group: list[GateTarget]) -> CircuitInstruction:
    """Return the instruction that applies ``operation`` to one of its target groups.

    The groups of a Pauli product measurement or rotation have no combiners, so they are put back between the factors.
    """
    targets: list[GateTarget] = list(group)
    if operation.name in _PAULI_PRODUCT_INSTRUCTIONS:
        targets = [t for i, factor in enumerate(group) for t in ([factor] if i == 0 else [target_combiner(), factor])]
    return CircuitInstruction(operation.name, targets, operation.gate_args_copy(), **_tag_kwargs(operation))


# Annotations that take no time step although their targets look like qubits: coordinates are metadata, and the
# targets of MPAD are measurement results.
_ZERO_TIME_INSTRUCTIONS = {"QUBIT_COORDS", "SHIFT_COORDS", "MPAD"}


def _is_annotation(operation: CircuitInstruction) -> bool:
    """Return True if ``operation`` is not an operation on qubits that takes a time step.

    These are instructions with no targets or with a target that is neither a qubit nor a combiner, for example
    ``DETECTOR`` and ``OBSERVABLE_INCLUDE``, as well as ``QUBIT_COORDS``, ``SHIFT_COORDS`` and ``MPAD``.
    A Pauli product measurement (``MPP``) takes a time step.
    """
    if operation.name in _ZERO_TIME_INSTRUCTIONS:
        return True
    targets = operation.targets_copy()
    return not targets or any(target.qubit_value is None and not target.is_combiner for target in targets)


def _relabel_target(target: GateTarget, qubit_mapping: dict[int, int] | int) -> GateTarget | int:
    """Return ``target`` with its qubit relabeled and its kind and inversion flag kept."""
    qubit = target.qubit_value
    if qubit is None:
        # Measurement record targets, sweep bits and Pauli product combiners refer to no qubit.
        return target
    new_qubit = qubit_mapping[qubit] if isinstance(qubit_mapping, dict) else qubit + qubit_mapping
    invert = target.is_inverted_result_target
    if target.is_x_target:
        return target_x(new_qubit, invert=invert)
    if target.is_y_target:
        return target_y(new_qubit, invert=invert)
    if target.is_z_target:
        return target_z(new_qubit, invert=invert)
    if invert:
        return target_inv(new_qubit)
    return new_qubit


def _tag_kwargs(operation: CircuitInstruction | CircuitRepeatBlock) -> dict[str, str]:
    """Return the keyword arguments that copy the tag of ``operation``.

    Stim added tags in version 1.15. With older versions, operations have no tag and the keyword is not accepted.
    """
    tag = getattr(operation, "tag", "")
    return {"tag": tag} if tag else {}


def relabel_qubits(circ: Circuit, qubit_mapping: dict[int, int] | int) -> Circuit:
    """Relabels the qubits in a stim circuit based on the given mapping.

    Only qubit indices change. Gate arguments, tags, inverted measurement results, Pauli targets, measurement record
    targets, sweep bits, and ``REPEAT`` blocks stay as they are. The targets of ``MPAD`` are measurement results, not
    qubits, so they also stay as they are.

    Parameters:
        circ: The original stim circuit.
        qubit_mapping: Either a dictionary mapping original qubit indices to new qubit indices or a constant offset to add to all qubit indices.

    Returns:
        A new stim circuit with qubits relabeled.
    """
    new_circ = Circuit()
    for op in circ:
        if isinstance(op, CircuitRepeatBlock):
            new_body = relabel_qubits(op.body_copy(), qubit_mapping)
            new_circ.append(CircuitRepeatBlock(op.repeat_count, new_body, **_tag_kwargs(op)))
            continue
        if op.name == "MPAD":
            new_circ.append(op)
            continue
        targets = [_relabel_target(t, qubit_mapping) for t in op.targets_copy()]
        new_circ.append(CircuitInstruction(op.name, targets, op.gate_args_copy(), **_tag_kwargs(op)))
    return new_circ


def qiskit_to_stim_circuit(qc: QuantumCircuit) -> Circuit:
    """Convert a Qiskit circuit to a Stim circuit.

    A Qiskit ``measure`` becomes a stim ``MR``, which also resets the qubit to |0>. A gate after a measurement
    therefore acts on |0>, unlike in Qiskit. The verification circuits of MQT QECC use this to reuse ancillas.
    Stim numbers the measurement results in the order of the measurements. The classical bits of the Qiskit circuit
    play no role.
    The output spans all ``qc.num_qubits`` qubits, also if no gate touches the last qubits.

    Args:
        qc: The Qiskit circuit to convert.

    Returns:
        The stim circuit.

    Raises:
        ValueError: If the circuit has an unsupported gate.
    """
    single_qubit_gate_map = {
        "h": "H",
        "x": "X",
        "y": "Y",
        "z": "Z",
        "s": "S",
        "sdg": "S_DAG",
        "sx": "SQRT_X",
        "measure": "MR",
        "reset": "R",
    }
    stim_circuit = Circuit()
    for gate in qc:
        op = gate.operation.name
        if op == "barrier":
            stim_circuit.append("TICK")  # ty: ignore[invalid-argument-type]
            continue
        qubits = [qc.find_bit(q)[0] for q in gate.qubits]
        if op in single_qubit_gate_map:
            stim_circuit.append(single_qubit_gate_map[op], qubits)
        elif op == "cx":
            stim_circuit.append("CX", qubits)
        else:
            msg = f"Unsupported gate: {op}"
            raise ValueError(msg)
    if stim_circuit.num_qubits < qc.num_qubits:
        # A stim circuit is only as wide as its highest qubit index. Keep the qubits that no gate touches.
        stim_circuit.append("I", [qc.num_qubits - 1])
    return stim_circuit


def compact_stim_circuit(circ: Circuit, scheduling_method: str = "asap") -> Circuit:
    """Move circuit instructions to the front and ignore TICKS.

    Args:
        circ: stim circuit to compact
        scheduling_method: Either "asap" (as soon as possible) or "alap" (as late as possible).

    Returns:
         A compacted stim circuit.
    """
    compact_circ = Circuit()
    for layer in collect_circuit_layers(circ, scheduling_method):
        compact_circ += layer
    return compact_circ


def compose_compact_stim_circuits(circs: list[Circuit], align: str = "start") -> Circuit:
    """Compose and compact multiple stim circuits.

    Args:
        circs: List of stim circuits to compose and compact.
        align: Either "start" (align at the start) or "end" (align at the end).

    Returns:
        A composed and compacted stim circuit.
    """
    if align not in {"start", "end"}:
        msg = "align must be 'start' or 'end'."
        raise ValueError(msg)

    composed_layers: list[Circuit] = []
    for circ in circs:
        layers = collect_circuit_layers(circ, "asap" if align == "start" else "alap")
        if align == "end":
            layers = layers[::-1]
        for i, layer_circ in enumerate(layers):
            if i < len(composed_layers):
                composed_layers[i] += layer_circ
            else:
                composed_layers.append(layer_circ)

    if align == "end":
        composed_layers.reverse()

    compose_circ = Circuit()
    for layer in composed_layers:
        compose_circ += layer
    return compose_circ


def collect_circuit_layers(circ: Circuit, scheduling_method: str = "asap") -> list[Circuit]:
    """Collect all layers that can be executed in parallel.

    Args:
        circ: Stim circuit to process.
        scheduling_method: Either "asap" (as soon as possible) or "alap" (as late as possible).

    Returns:
        list of circuit layers. All instructions in one layer can be executed in parallel. Up to the order of
        instructions on different qubits and the removed ``TICK`` instructions, it holds that
        circ=sum(collect_circuit_layers(circ)). The instructions keep their gate arguments, targets and tags.

    Raises:
        ValueError: If the circuit has a ``REPEAT`` block, an ``ELSE_CORRELATED_ERROR``, or an instruction that does not
            act on qubits only, for example ``DETECTOR``, ``OBSERVABLE_INCLUDE`` or ``MPP``. Moving such an instruction
            to another layer would change its meaning.
    """
    if scheduling_method not in {"asap", "alap"}:
        msg = "scheduling_method must be 'asap' or 'alap'."
        raise ValueError(msg)

    # Copy the circuit and separate all instructions by ticks
    circ_copy = Circuit()
    for instr in circ:
        if instr.name == "REPEAT":
            msg = "collect_circuit_layers does not support REPEAT blocks."
            raise ValueError(msg)
        assert isinstance(instr, CircuitInstruction)
        if instr.name == "TICK":
            continue
        if instr.name == "MPP":
            msg = "collect_circuit_layers does not support MPP, because it measures a product of qubits."
            raise ValueError(msg)
        if instr.name == "ELSE_CORRELATED_ERROR":
            # it depends on the instructions before it in its chain, which the layering could move after it
            msg = (
                "collect_circuit_layers does not support ELSE_CORRELATED_ERROR, because its chain must keep its order."
            )
            raise ValueError(msg)
        if _is_annotation(instr):
            msg = f"collect_circuit_layers does not support {instr.name}, because it does not act on qubits only."
            raise ValueError(msg)
        for grp in instr.target_groups():
            circ_copy.append(_target_group_instruction(instr, grp))
            circ_copy.append("TICK", [])

    if scheduling_method == "alap":
        circ_copy = circ_copy[::-1]  # Reverse the circuit for ALAP scheduling

    # Now work with the copied circuit
    circ = circ_copy
    n_qubits = circ.num_qubits
    layers: list[list[CircuitInstruction]] = []

    while len(circ) > 0:
        # A list, because a circuit merges consecutive instructions with the same name, which would fix their order.
        layer: list[CircuitInstruction] = []
        qubit_layer_used = [False] * n_qubits  # Track used qubits in this layer
        # After a measurement stays out of this layer, no later measurement may enter it. Otherwise the order of the
        # measurement results would change.
        measurement_skipped = False
        instr_to_delete = []  # Track instructions to delete after adding them to the layer
        idx = 0

        while idx < len(circ):
            instr = circ[idx]

            # Skip TICK instructions
            while instr is not None and instr.name == "TICK" and idx < len(circ):
                circ.pop(idx)
                instr = circ[idx] if idx < len(circ) else None

            if instr is None:  # No more instructions to process
                break

            qubits = get_stim_qubit_values(instr)

            # also pair measurements such as MZZ and heralded noise channels write to the measurement record
            is_measurement = gate_data(instr.name).produces_measurements
            # Check if any qubit from this instruction is already used in the layer
            if not any(qubit_layer_used[q] for q in qubits) and not (is_measurement and measurement_skipped):
                assert isinstance(instr, CircuitInstruction)
                layer.append(instr)
                instr_to_delete.append(idx)  # Mark this instruction for removal
            elif is_measurement:
                measurement_skipped = True

            # Mark the qubits used in this instruction
            for q in qubits:
                qubit_layer_used[q] = True

            idx += 1

        # Add the layer to the list
        layers.append(layer)

        # Remove the instructions that were added to the layer
        for n_deleted, gate_idx in enumerate(instr_to_delete):
            circ.pop(gate_idx - n_deleted)

    if scheduling_method == "alap":
        # Reverse the layers back for ALAP scheduling. Also restore the order inside each layer, which sets the
        # order of the measurement results.
        layers = [layer[::-1] for layer in reversed(layers)]

    return [_circuit_from_instructions(layer) for layer in layers]


def _circuit_from_instructions(instructions: list[CircuitInstruction]) -> Circuit:
    """Return a circuit with the given instructions in the given order."""
    circ = Circuit()
    for instr in instructions:
        circ.append(instr)
    return circ


def depth(circ: Circuit) -> int:
    """Calculate the depth of a stim circuit.

    Args:
        circ: The stim circuit to analyze.

    Returns:
        The depth of the circuit.
    """
    return len(collect_circuit_layers(circ, scheduling_method="asap"))


def remove_single_qubit_gates(circ: Circuit) -> Circuit:
    """Remove all single-qubit gates from a stim circuit.

    Args:
        circ: The stim circuit to filter.

    Returns:
        A new stim circuit with single-qubit gates removed.
    """
    new_circ = Circuit()
    for op in circ:
        assert isinstance(op, CircuitInstruction)
        if all(len(grp) == 1 for grp in op.target_groups()):
            continue
        new_circ.append(op)
    return new_circ


def remove_swap_gates(circ: Circuit) -> Circuit:
    """Remove all SWAP gates from a stim circuit.

    Args:
        circ: The stim circuit to filter.

    Returns:
        A new stim circuit with SWAP gates removed.
    """
    new_circ = Circuit()
    for op in circ:
        if op.name == "SWAP":
            continue
        new_circ.append(op)
    return new_circ


def two_qubit_gate_depth(circ: Circuit, *, count_swaps: bool = False) -> int:
    """Calculate the two-qubit gate depth of a stim circuit.

    Args:
        circ: The stim circuit to analyse.
        count_swaps: If ``True``, SWAP gates are included in the depth
            calculation. Defaults to ``False``.

    Returns:
        The two-qubit gate depth of the circuit.
    """
    circ = remove_single_qubit_gates(circ)
    if not count_swaps:
        circ = remove_swap_gates(circ)
    return depth(circ)


def _check_no_mpp(circ: Circuit) -> None:
    """Raise a ValueError if ``circ`` has a Pauli product measurement."""
    if any(instr.name == "MPP" for instr in circ):
        msg = "Pauli product measurements (MPP) are not supported."
        raise ValueError(msg)


def unmeasured_qubits(circ: Circuit) -> list[int]:
    """Return a list of qubits that are not measured in circ.

    Raises:
        ValueError: If the circuit has a Pauli product measurement (``MPP``).
    """
    _check_no_mpp(circ)
    measured_qubits: set[int] = set()

    for instr in circ:
        if instr.name in STIM_MEASUREMENTS:
            measured_qubits.update(get_stim_qubit_values(instr))

    all_qubits = set(range(circ.num_qubits))
    return list(all_qubits - measured_qubits)


def measured_qubits(circ: Circuit) -> list[int]:
    """Return a list of qubits that are measured in circ.

    The qubits are in the ordered according to when they are measured.

    Raises:
        ValueError: If the circuit has a Pauli product measurement (``MPP``).
    """
    _check_no_mpp(circ)
    measured_qubits: list[int] = []

    for instr in circ:
        if instr.name in STIM_MEASUREMENTS:
            measured_qubits.extend(get_stim_qubit_values(instr))

    return measured_qubits


def compose_circuits(
    circ1: Circuit,
    circ2: Circuit,
    wiring: dict[int, int] | None = None,
    num_qubits1: int | None = None,
    num_qubits2: int | None = None,
) -> tuple[Circuit, dict[int, int], dict[int, int]]:
    """Compose two Stim circuits.

    The circuits are composed only along the qubits that are connected by the `wiring` dict.
    All other qubits are assumed to be unconnected.
    If wire is None, then the circuits are simply vertically stacked.

    The composed circuit numbers its qubits in this order: first the qubits of `circ1` that
    `wiring` does not connect, in ascending order; then the qubits of `circ2` that `wiring` does
    not connect, in ascending order; then the connected qubits, in the order of `wiring`.

    Args:
        circ1: The first stim circuit.
        circ2: The second stim circuit.
        wiring: Optional dict mapping outputs of `circ1` to inputs of `circ2`.
        num_qubits1: Number of qubits of `circ1`. A `stim.Circuit` is only as wide as the
            highest qubit index it mentions, so trailing qubits that no gate touches have to be
            given here. If `None`, the number of qubits of `circ1` is used.
        num_qubits2: Number of qubits of `circ2`, as `num_qubits1`.

    Returns:
        A tuple containing the composed stim circuit and two mappings:
        - mapping1: Maps qubits of circ1 to the composed circuit.
        - mapping2: Maps qubits of circ2 to the composed circuit.

    Raises:
        ValueError: If `num_qubits1` or `num_qubits2` is smaller than the number of qubits of its circuit.
    """
    if wiring is None:
        wiring = {}
    if num_qubits1 is None:
        num_qubits1 = circ1.num_qubits
    if num_qubits2 is None:
        num_qubits2 = circ2.num_qubits
    if num_qubits1 < circ1.num_qubits or num_qubits2 < circ2.num_qubits:
        msg = "Given number of qubits is smaller than the number of qubits of the circuit."
        raise ValueError(msg)

    connected = wiring.keys()
    # Sort the qubits, because the iteration order of a set of integers is not always ascending.
    non_connected_circ1 = sorted(set(range(num_qubits1)) - set(connected))
    non_connected_circ2 = sorted(set(range(num_qubits2)) - set(wiring.values()))
    # map non-connected of circ1 to the first n_connected qubits
    non_connected_mapping1 = {q: i for i, q in enumerate(non_connected_circ1)}
    # map non-connected of circ 2 to the qubits n_connected...n_connected + len(circ2)-1
    non_connected_mapping2 = {q: i + len(non_connected_circ1) for i, q in enumerate(non_connected_circ2)}
    # map connected qubits to the last n_connected qubits
    connected_mapping1 = {q: i + len(non_connected_circ1) + len(non_connected_circ2) for i, q in enumerate(connected)}
    connected_mapping2 = {
        wiring[q]: i + len(non_connected_circ1) + len(non_connected_circ2) for i, q in enumerate(connected)
    }

    mapping1 = {**non_connected_mapping1, **connected_mapping1}
    mapping2 = {**non_connected_mapping2, **connected_mapping2}

    composed = circ1.copy()
    composed = relabel_qubits(composed, mapping1)
    circ2_relabelled = relabel_qubits(circ2, mapping2)
    composed += circ2_relabelled
    return composed, mapping1, mapping2


def num_two_qubit_gates(circ: Circuit, *, count_swaps: bool = False) -> int:
    """Return the number of two-qubit gates in a stim circuit.

    Args:
        circ: The stim circuit to analyse.
        count_swaps: If ``True``, SWAP gates are counted as two-qubit gates.
            Defaults to ``False``.

    Returns:
        The number of two-qubit gates.
    """
    num_tqg = 0
    for op in circ:
        assert isinstance(op, CircuitInstruction)
        if op.name == "SWAP" and not count_swaps:
            continue
        for grp in op.target_groups():
            if len(grp) == 2:
                num_tqg += 1

    return num_tqg
