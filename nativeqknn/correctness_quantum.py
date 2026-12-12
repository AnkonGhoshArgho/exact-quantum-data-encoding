from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
from itertools import product
import random
from .ir import ResourceLimit
HARD_MAX_QUBITS = 20
STATEVECTOR_ATOL = 1e-10

@dataclass(frozen=True)
class Cyclotomic8:
    coefficients: tuple = (0, 0, 0, 0)

    def __post_init__(self):
        if len(self.coefficients) != 4:
            raise ValueError('four rational coefficients are required')
        object.__setattr__(self, 'coefficients', tuple((Fraction(x) for x in self.coefficients)))

    @classmethod
    def scalar(cls, value):
        return cls((value, 0, 0, 0))

    @staticmethod
    def _coerce(value):
        return value if isinstance(value, Cyclotomic8) else Cyclotomic8.scalar(value)

    def __add__(self, other):
        other = self._coerce(other)
        return Cyclotomic8(tuple((a + b for (a, b) in zip(self.coefficients, other.coefficients))))
    __radd__ = __add__

    def __neg__(self):
        return Cyclotomic8(tuple((-x for x in self.coefficients)))

    def __sub__(self, other):
        return self + -self._coerce(other)

    def __mul__(self, other):
        other = self._coerce(other)
        result = [Fraction(0) for _ in range(4)]
        for (i, a) in enumerate(self.coefficients):
            for (j, b) in enumerate(other.coefficients):
                degree = i + j
                result[degree % 4] += a * b * (-1 if degree >= 4 else 1)
        return Cyclotomic8(tuple(result))
    __rmul__ = __mul__

    def __pow__(self, exponent):
        if type(exponent) is not int or exponent < 0:
            raise ValueError('nonnegative integer exponent required')
        result = ONE
        for _ in range(exponent):
            result = result * self
        return result

    def json_coefficients(self):
        return [str(x) for x in self.coefficients]
ZERO = Cyclotomic8.scalar(0)
ONE = Cyclotomic8.scalar(1)
ZETA = Cyclotomic8((0, 1, 0, 0))
H_FACTOR = Cyclotomic8((0, Fraction(1, 2), 0, Fraction(-1, 2)))
T_DAGGER = Cyclotomic8((0, 0, 0, -1))

def _exact_three_qubit_evolution(gates, basis):
    state = {basis: ONE}
    for (op, *wires) in gates:
        arity = {'x': 1, 'cx': 2, 'h': 1, 't': 1, 'tdg': 1}.get(op)
        if arity is None or len(wires) != arity or len(set(wires)) != arity:
            raise ValueError(f'unsupported or aliased certificate gate: {(op, *wires)}')
        if any((type(q) is not int or not 0 <= q < 3 for q in wires)):
            raise ValueError('certificate gate outside three-qubit register')
        updated = {}

        def add(index, value):
            updated[index] = updated.get(index, ZERO) + value
        for (index, amplitude) in state.items():
            target = 1 << wires[-1]
            if op == 'h':
                add(index & ~target, amplitude * H_FACTOR)
                add(index | target, amplitude * H_FACTOR * (-1 if index & target else 1))
            elif op in ('t', 'tdg'):
                factor = (ZETA if op == 't' else T_DAGGER) if index & target else ONE
                add(index, amplitude * factor)
            else:
                flip = op == 'x' or bool(index & 1 << wires[0])
                add(index ^ target if flip else index, amplitude)
        state = {index: value for (index, value) in updated.items() if value != ZERO}
    return state

def certify_toffoli(gates=None):
    if gates is None:
        from .ir import Circuit
        circuit = Circuit()
        (a, b, target) = circuit.alloc(3)
        circuit.ccx(a, b, target)
        gates = tuple(circuit.primitive_gates())
    else:
        gates = tuple((tuple(gate) for gate in gates))
    differences = []
    try:
        for basis in range(8):
            actual = _exact_three_qubit_evolution(gates, basis)
            answer = basis ^ (4 if basis & 1 and basis & 2 else 0)
            for row in range(8):
                expected = ONE if row == answer else ZERO
                if actual.get(row, ZERO) != expected:
                    differences.append({'input': basis, 'output': row, 'expected': expected.json_coefficients(), 'actual': actual.get(row, ZERO).json_coefficients()})
    except (TypeError, ValueError) as error:
        return {'status': 'FAIL', 'error': str(error), 'differences': differences}
    counts = Counter((gate[0] for gate in gates))
    return {'status': 'PASS' if not differences else 'FAIL', 'field': 'Q[zeta_8]/(zeta_8^4+1), exact Fraction coefficients', 'basis_columns': 8, 'amplitudes_checked': 64, 'phase_sensitive': True, 'floating_point_used': False, 'primitive_counts': dict(counts), 'differences': differences, 'scope': 'exact local Toffoli unitary; circuit composition follows by linearity'}
_SMOKE = ({'id': 'exact_toffoli_cyclotomic', 'operation': 'phase_certificate'}, {'id': 'coherent_affine_encoder', 'operation': 'encoder', 'limit': 16, 'schema': {'kind': 'GF2_ADDRESS_AFFINE', 'n': 4, 'w': 1, 'signed': False}}, {'id': 'coherent_affine_point', 'operation': 'point', 'limit': 16, 'schema': {'kind': 'GF2_ADDRESS_AFFINE', 'n': 4, 'w': 1, 'signed': False}}, {'id': 'coherent_raw_signed_knn', 'operation': 'knn', 'limit': 16, 'schema': {'kind': 'RAW', 'n': 1, 'w': 1, 'signed': True}, 'length': 1, 'k': 1}, {'id': 'coherent_residual_full_unsigned', 'operation': 'residual', 'limit': 18, 'schema': {'kind': 'PREFIX', 'n': 1, 'w': 1, 'signed': False, 'residual_bits': 1}, 'length': 1, 'k': 1}, {'id': 'coherent_encoder_point_live_io_invalid_address', 'operation': 'point', 'limit': 16, 'schema': {'kind': 'PREFIX', 'n': 3, 'w': 1, 'signed': True, 'residual_bits': 0}, 'lifecycle': True})
_FULL_ADDITIONS = ({'id': 'coherent_residual_zero_width_extension', 'operation': 'residual', 'limit': 18, 'schema': {'kind': 'PREFIX', 'n': 2, 'w': 1, 'signed': True, 'residual_bits': 0}, 'length': 2, 'k': 1}, {'id': 'coherent_raw_signed_top_two', 'operation': 'knn', 'limit': 18, 'schema': {'kind': 'RAW', 'n': 2, 'w': 1, 'signed': True}, 'length': 1, 'k': 2}, {'id': 'coherent_pair_grouped_top_two', 'operation': 'pair_grouped', 'limit': 18, 'schema': {'kind': 'PAIR', 'n': 2, 'w': 1, 'signed': True}, 'length': 1, 'k': 2})

def plan_quantum_checks(profile):
    import copy
    if profile not in ('smoke', 'full'):
        raise ValueError('profile must be smoke or full')
    return copy.deepcopy(list(_SMOKE + (_FULL_ADDITIONS if profile == 'full' else ())))

def quantum_job_ids(profile):
    return [definition['id'] for definition in plan_quantum_checks(profile)]

def _flatten(register):
    if not register:
        return ()
    if isinstance(register[0], int):
        return tuple(register)
    return tuple((wire for word in register for wire in _flatten(word)))

def _build(definition):
    from .memory import MemorySpec, build_encoder
    from .system import build_knn, build_lifecycle, build_point
    spec = MemorySpec(**definition['schema'])
    operation = definition['operation']
    if operation == 'encoder':
        (circuit, packed, cleared) = build_encoder(spec)
        raw = tuple(range(spec.n * spec.w))
        if len(packed) != spec.storage_qubits or set(packed) & set(cleared) or set(packed) | set(cleared) != set(raw):
            raise AssertionError('encoder output layout does not partition the original input')
        return (circuit, {'memory': packed}, {'raw_input': raw}, spec)
    if operation == 'point':
        program = build_point(spec)
    elif operation == 'knn':
        program = build_knn(spec, definition['length'], definition['k'])
    elif operation == 'residual':
        from .residual_query import build_residual_knn
        program = build_residual_knn(spec, definition['length'], definition['k'])
    elif operation == 'pair_grouped':
        from .pair_query import build_polynomial_knn
        program = build_polynomial_knn(spec, definition['length'], definition['k'], grouped_pairs=True)
    else:
        raise ValueError('unknown quantum-check operation')
    if definition.get('lifecycle'):
        program = build_lifecycle(program)
        raw = set(program.metadata['raw_input'])
        for (name, register) in program.registers.items():
            if name != 'memory' and raw & set(_flatten(register)):
                raise AssertionError('external live quantum IO aliases the original raw input')
    return (program.circuit, program.registers, program.metadata, spec)

def _independent_pairs(definition, registers, metadata):
    from .correctness_reference import exact_knn, native_bounds, packed_memory, raw_memory, read_word, supports_family, write_word
    schema = definition['schema']
    (n, w) = (schema['n'], schema['w'])
    (low, high) = native_bounds(w, schema['signed'])
    domain = tuple(range(low, high + 1))
    datasets = [values for values in product(domain, repeat=n) if supports_family(schema, values)]
    if not datasets:
        raise AssertionError('quantum fixture has no independent family members')
    mask = (1 << w) - 1
    operation = definition['operation']
    for values in datasets:
        compact = packed_memory(schema, values)
        if operation == 'encoder':
            yield (raw_memory(values, w), write_word(0, registers['memory'], compact))
            continue
        if definition.get('lifecycle'):
            raw = raw_memory(values, w)
            initial_memory = write_word(0, metadata['raw_input'], raw)
        else:
            initial_memory = write_word(0, registers['memory'], compact)
        expected_memory = write_word(0, registers['memory'], compact)
        if operation == 'point':
            for address in range(1 << len(registers['address'])):
                for fill in range(1 << w):
                    initial = write_word(initial_memory, registers['address'], address)
                    initial = write_word(initial, registers['output'], fill)
                    expected = write_word(expected_memory, registers['address'], address)
                    value = values[address] & mask if address < n else 0
                    expected = write_word(expected, registers['output'], fill ^ value)
                    yield (initial, expected)
            continue
        for query in product(domain, repeat=definition['length']):
            (initial_query, expected_query) = (initial_memory, expected_memory)
            for (word, value) in zip(registers['query'], query):
                initial_query = write_word(initial_query, word, value & mask)
                expected_query = write_word(expected_query, word, value & mask)
            answers = exact_knn(values, query, definition['k'])
            outputs = tuple(registers['output_ids']) + tuple(registers['output_distances'])
            for fills in product(*(range(1 << len(word)) for word in outputs)):
                (initial, expected) = (initial_query, expected_query)
                for (word, fill) in zip(outputs, fills):
                    initial = write_word(initial, word, fill)
                    expected = write_word(expected, word, fill)
                for ((distance, identifier), idword, distword) in zip(answers, registers['output_ids'], registers['output_distances']):
                    expected = write_word(expected, idword, read_word(initial, idword) ^ identifier)
                    expected = write_word(expected, distword, read_word(initial, distword) ^ distance)
                yield (initial, expected)

def run_quantum_check(definition, seed=0, max_qubits=20):
    if type(max_qubits) is not int or not 1 <= max_qubits <= HARD_MAX_QUBITS:
        raise ValueError(f'max_qubits must be within 1..{HARD_MAX_QUBITS}')
    identifier = definition['id']
    if definition['operation'] == 'phase_certificate':
        return {'id': identifier, **certify_toffoli()}
    (circuit, registers, metadata, spec) = _build(definition)
    width = circuit.n_qubits
    cap = min(max_qubits, definition['limit'])
    if width > cap:
        raise ResourceLimit(f'{identifier}: {width} qubits exceeds dense-check cap {cap}')
    import numpy as np
    from qiskit.quantum_info import Statevector
    pairs = list(_independent_pairs(definition, registers, metadata))
    (inputs, destinations) = ([pair[0] for pair in pairs], [pair[1] for pair in pairs])
    if len(set(inputs)) != len(inputs) or len(set(destinations)) != len(destinations):
        raise AssertionError('independent quantum fixture is not an injective permutation')
    if not pairs or any((index < 0 or index.bit_length() > width for pair in pairs for index in pair)):
        raise AssertionError('independent quantum fixture does not fit the actual circuit')
    digest = hashlib.sha256(f'{seed}:{identifier}'.encode()).digest()
    generator = random.Random(int.from_bytes(digest, 'big'))
    coefficients = [complex(generator.uniform(-1, 1), generator.uniform(-1, 1)) for _ in pairs]
    norm = sum((abs(value) ** 2 for value in coefficients)) ** 0.5
    initial = np.zeros(1 << width, dtype=complex)
    expected = np.zeros_like(initial)
    for ((before, after), coefficient) in zip(pairs, coefficients):
        initial[before] = coefficient / norm
        expected[after] = coefficient / norm
    actual = Statevector(initial).evolve(circuit.qiskit(decompose=True)).data
    error = actual - expected
    passed = bool(np.allclose(actual, expected, rtol=0, atol=STATEVECTOR_ATOL))
    visible = set((q for register in registers.values() for q in _flatten(register)))
    workspace_mask = (1 << width) - 1 ^ sum((1 << q for q in visible))
    indices = np.arange(1 << width, dtype=np.uint64)
    workspace_values = actual[indices & workspace_mask != 0]
    leakage = float(np.vdot(workspace_values, workspace_values).real)
    return {'id': identifier, 'status': 'PASS' if passed else 'FAIL', 'backend': 'qiskit.quantum_info.Statevector, actual Clifford+T gates', 'qubits': width, 'dense_cap': cap, 'dense_dimension': 1 << width, 'logical_gates': len(circuit.gates), 'primitive_gates': sum((1 for _ in circuit.primitive_gates())), 'input_support': len(pairs), 'amplitudes_compared': 1 << width, 'maximum_amplitude_error': float(np.max(np.abs(error))), 'vector_l2_error': float(np.linalg.norm(error)), 'workspace_leakage_probability': leakage, 'workspace_clean_verified': passed, 'phase_sensitive': True, 'arbitrary_outputs_exhausted': definition['operation'] != 'encoder', 'data_query_output_joint_complex_superposition': True, 'reference': 'independent integer specification, full native values and deterministic ties', 'atol': STATEVECTOR_ATOL, 'rtol': 0, 'includes_encoder': bool(definition.get('lifecycle') or definition['operation'] == 'encoder'), 'schema': dict(definition['schema'])}

def run_quantum_job(job_id, seed=0, max_qubits=20):
    definitions = {item['id']: item for item in plan_quantum_checks('full')}
    if job_id not in definitions:
        raise ValueError(f'unknown quantum-check job: {job_id}')
    return run_quantum_check(definitions[job_id], seed, max_qubits)

def run_quantum_checks(profile, seed=0, max_qubits=20):
    details = []
    for definition in plan_quantum_checks(profile):
        try:
            details.append(run_quantum_check(definition, seed, max_qubits))
        except ResourceLimit as error:
            details.append({'id': definition['id'], 'status': 'RESOURCE_LIMIT', 'error': str(error)})
        except Exception as error:
            details.append({'id': definition['id'], 'status': 'ERROR', 'error': f'{type(error).__name__}: {error}'})
    counts = Counter((item['status'] for item in details))
    status = 'FAIL' if counts['FAIL'] else 'PARTIAL' if counts['ERROR'] or counts['RESOURCE_LIMIT'] else 'PASS'
    return {'status': status, 'profile': profile, 'seed': seed, 'planned': len(details), 'passed': counts['PASS'], 'failed': counts['FAIL'], 'errors': counts['ERROR'], 'resource_limits': counts['RESOURCE_LIMIT'], 'details': details, 'hard_dense_qubit_limit': HARD_MAX_QUBITS}
