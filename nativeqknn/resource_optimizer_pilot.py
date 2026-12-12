from collections import Counter
import hashlib
import struct

def canonical(gate):
    (op, *wires) = gate
    if op not in ('x', 'cx', 'ccx') or len(wires) != {'x': 1, 'cx': 2, 'ccx': 3}[op]:
        raise ValueError('only exact X/CX/CCX gates can be rewritten')
    if len(set(wires)) != len(wires):
        raise ValueError('aliased primitive')
    return (op, *sorted(wires[:-1]), wires[-1])

def commute(left, right):
    return left[-1] not in right[1:-1] and right[-1] not in left[1:-1]

def cancel_commuting(gates, window=64):
    if type(window) is not int or window < 1:
        raise ValueError('positive rewrite window required')
    (output, locations) = ([], {})
    for item in gates:
        gate = canonical(item)
        positions = locations.setdefault(gate, [])
        previous = positions[-1] if positions else None
        if previous is not None and len(output) - previous <= window and all((other is None or commute(gate, other) for other in output[previous + 1:])):
            output[previous] = None
            positions.pop()
        else:
            positions.append(len(output))
            output.append(gate)
    return [gate for gate in output if gate is not None]

def rccx(a, b, target):
    return [('h', target), ('t', target), ('cx', b, target), ('tdg', target), ('cx', a, target), ('t', target), ('cx', b, target), ('tdg', target), ('h', target)]

def dagger(gates):
    inverse = {'x': 'x', 'cx': 'cx', 'h': 'h', 't': 'tdg', 'tdg': 't'}
    return [(inverse[gate[0]], *gate[1:]) for gate in reversed(gates)]

def certify_rccx():
    from .correctness_quantum import _exact_three_qubit_evolution, ZETA
    allowed_phases = {ZETA ** power for power in range(8)}
    for basis in range(8):
        state = _exact_three_qubit_evolution(rccx(0, 1, 2), basis)
        expected = basis ^ (4 if basis & 1 and basis & 2 else 0)
        if set(state) != {expected} or state[expected] not in allowed_phases:
            raise AssertionError('relative-phase gate is not the required monomial Toffoli')
    return {'status': 'PASS', 'basis_columns': 8, 'arithmetic': 'exact_Q_zeta8', 'property': 'same_Toffoli_permutation_with_unit_modulus_diagonal_phase'}

def relative_phase_envelope(circuit, outputs):
    outputs = frozenset(outputs)
    if any((type(wire) is not int or not 0 <= wire < circuit.n_qubits for wire in outputs)):
        raise ValueError('output wire outside circuit')
    gates = [canonical(gate) for gate in circuit.gates]
    if not outputs or any((set(gate[1:-1]) & outputs for gate in gates)):
        return {'eligible': False, 'reason': 'outputs_missing_or_used_as_controls'}
    length = 0
    while 2 * length < len(gates):
        (left, right) = (gates[length], gates[-1 - length])
        if left != right or set(left[1:]) & outputs:
            break
        length += 1
    if not length or 2 * length >= len(gates):
        return {'eligible': False, 'reason': 'no_nontrivial_compute_copy_uncompute_envelope'}
    middle = gates[length:len(gates) - length]
    stack = []
    for gate in middle:
        if gate[-1] in outputs:
            continue
        if stack and stack[-1] == gate:
            stack.pop()
        else:
            stack.append(gate)
    if stack:
        return {'eligible': False, 'reason': 'middle_nonoutput_identity_not_certified'}
    pairs = sum((gate[0] == 'ccx' for gate in gates[:length]))
    return {'eligible': bool(pairs), 'reason': 'certified' if pairs else 'no_paired_Toffolis', 'prefix_logical_gates': length, 'middle_logical_gates': len(middle), 'paired_toffolis': pairs, 'replaced_toffoli_occurrences': 2 * pairs, 'proof': 'A_prime=D_A; M_fixes_nonoutputs; D_M=M_D; use_true_A_prime_dagger', 'measurement_used': False, 'same_complete_unitary': True}

def cancel_in_envelope(circuit, outputs, window=64):
    certificate = relative_phase_envelope(circuit, outputs)
    if not certificate['eligible']:
        return cancel_commuting(circuit.gates, window)
    length = certificate['prefix_logical_gates']
    prefix = cancel_commuting(circuit.gates[:length], window)
    return prefix + circuit.gates[length:len(circuit.gates) - length] + list(reversed(prefix))

def _exact_primitives(gates):
    from .ir import Circuit
    circuit = Circuit()
    circuit.gates = list(gates)
    yield from circuit.primitive_gates()

def compiled_primitives(circuit, outputs, relative=False):
    certificate = relative_phase_envelope(circuit, outputs) if relative else {'eligible': False}
    if not certificate['eligible']:
        yield from circuit.primitive_gates()
        return
    length = certificate['prefix_logical_gates']
    prefix = circuit.gates[:length]
    for gate in prefix:
        if gate[0] == 'ccx':
            yield from rccx(*gate[1:])
        else:
            yield gate
    yield from _exact_primitives(circuit.gates[length:len(circuit.gates) - length])
    for gate in reversed(prefix):
        if gate[0] == 'ccx':
            yield from dagger(rccx(*gate[1:]))
        else:
            yield gate

def compiled_metrics(circuit, outputs, relative=False):
    (counts, clock, tclock) = (Counter(), [0] * circuit.n_qubits, [0] * circuit.n_qubits)
    digest = hashlib.sha256()
    codes = {'x': 1, 'cx': 2, 'h': 3, 't': 4, 'tdg': 5}
    for (op, *wires) in compiled_primitives(circuit, outputs, relative=relative):
        counts[op] += 1
        digest.update(bytes((codes[op],)))
        digest.update(struct.pack('<' + 'I' * len(wires), *wires))
        depth = 1 + max((clock[wire] for wire in wires))
        tdepth = (op in ('t', 'tdg')) + max((tclock[wire] for wire in wires))
        for wire in wires:
            (clock[wire], tclock[wire]) = (depth, tdepth)
    return {'qubits': circuit.n_qubits, 'logical_gates': len(circuit.gates), 'clifford_t_gates': sum(counts.values()), 'primitive_counts': dict(counts), 't_count': counts['t'] + counts['tdg'], 'cx_count': counts['cx'], 'depth': max(clock, default=0), 't_depth_schedule': max(tclock, default=0), 'relative_phase_certificate': relative_phase_envelope(circuit, outputs) if relative else None, 'compiled_stream_sha256': digest.hexdigest(), 'compiled_stream_hash_format': 'opcode_u8_1X_2CX_3H_4T_5TDG_then_wires_u32le', 'measurement_used': False, 'connectivity': 'all_to_all_logical_no_routing'}

def compiled_qiskit(circuit, outputs, relative=False):
    from qiskit import QuantumCircuit
    result = QuantumCircuit(circuit.n_qubits)
    for (op, *wires) in compiled_primitives(circuit, outputs, relative=relative):
        getattr(result, op)(*wires)
    return result
