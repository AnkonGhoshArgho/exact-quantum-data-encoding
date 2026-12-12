from itertools import product
from . import correctness
from .adaptive_campaign_checks import joint_pack_independent
from .correctness_reference import exact_knn, native_bounds, raw_memory, read_word, write_word
from .resource_optimizer_pilot import compiled_metrics, compiled_primitives
from .resource_pilot import dense_checks
from .unified_encoding_pilot import JointPrefixPairSpec, build_joint_encoder, build_joint_lifecycle, build_joint_query
BACKEND = 'combined_envelope_relative'
PHASE_TOLERANCE = 1e-10
HARD_DENSE_QUBITS = 20

def _seed(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError('nonnegative plain integer seed required')
    return seed

def _outputs(program):
    names = ('output',) if program.operation == 'point' else ('output_ids', 'output_distances')
    return tuple((wire for name in names for wire in correctness._flatten(program.registers[name])))

def _phase_check(qubits, primitives, pairs, seed):
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    if type(qubits) is not int or not 1 <= qubits <= HARD_DENSE_QUBITS:
        raise AssertionError('compiled dense check exceeded the hard allocation bound')
    pairs = list(pairs)
    if not pairs or len({a for (a, _) in pairs}) != len(pairs) or len({b for (_, b) in pairs}) != len(pairs):
        raise AssertionError('independent full-state dense mapping is empty or not injective')
    if any((type(state) is not int or not 0 <= state < 1 << qubits for pair in pairs for state in pair)):
        raise AssertionError('independent dense witness is outside the physical circuit')
    rng = np.random.default_rng(_seed(seed))
    amplitudes = rng.normal(size=len(pairs)) + 1j * rng.normal(size=len(pairs))
    amplitudes /= np.linalg.norm(amplitudes)
    initial = np.zeros(1 << qubits, dtype=complex)
    expected = np.zeros_like(initial)
    for ((before, after), amplitude) in zip(pairs, amplitudes):
        (initial[before], expected[after]) = (amplitude, amplitude)
    circuit = QuantumCircuit(qubits)
    stream = list(primitives)
    for (operation, *wires) in stream:
        if operation not in ('x', 'h', 'cx', 't', 'tdg') or len(wires) != (2 if operation == 'cx' else 1) or len(set(wires)) != len(wires) or any((type(wire) is not int or not 0 <= wire < qubits for wire in wires)):
            raise AssertionError('invalid compiled quantum primitive')
        getattr(circuit, operation)(*wires)
    actual = Statevector(initial).evolve(circuit).data
    error = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, atol=PHASE_TOLERANCE, rtol=0):
        raise AssertionError(f'compiled complex amplitudes or clean workspace failed: {error}')
    return {'status': 'PASS', 'qubits': qubits, 'input_support': len(pairs), 'amplitudes_compared': len(actual), 'maximum_amplitude_error': error, 'compiled_gates_executed': len(stream), 'compiled_stream_json_sha256': correctness._digest(stream), 'all_physical_wires_compared': True, 'global_phase_discarded': False}

def _physical_query_map(program, lifecycle, encoder):
    gates = lifecycle.circuit.gates
    if gates[:len(encoder.gates)] != encoder.gates:
        raise AssertionError('actual lifecycle does not begin with the exact encoder')
    tail = gates[len(encoder.gates):]
    if len(tail) != len(program.circuit.gates):
        raise AssertionError('actual lifecycle query length differs')
    mapping = {}

    def bind(logical, physical):
        if logical in mapping and mapping[logical] != physical:
            raise AssertionError('lifecycle query physical map is inconsistent')
        mapping[logical] = physical
    for (name, register) in program.registers.items():
        original = correctness._flatten(register)
        actual = correctness._flatten(lifecycle.registers[name])
        if len(original) != len(actual):
            raise AssertionError('lifecycle interface width changed')
        for (logical, physical) in zip(original, actual):
            bind(logical, physical)
    for (original, actual) in zip(program.circuit.gates, tail):
        if original[0] != actual[0] or len(original) != len(actual):
            raise AssertionError('lifecycle query primitive changed')
        for (logical, physical) in zip(original[1:], actual[1:]):
            bind(logical, physical)
    if len(set(mapping.values())) != len(mapping):
        raise AssertionError('lifecycle query physical map is not injective')
    if any((type(q) is not int or not 0 <= q < lifecycle.circuit.n_qubits for q in mapping.values())):
        raise AssertionError('lifecycle physical map references an invalid wire')
    available = iter((q for q in range(lifecycle.circuit.n_qubits) if q not in set(mapping.values())))
    for wire in range(program.circuit.n_qubits):
        if wire not in mapping:
            try:
                mapping[wire] = next(available)
            except StopIteration as error:
                raise AssertionError('lifecycle has too few independent physical coordinates') from error
    if len(set(mapping.values())) != program.circuit.n_qubits:
        raise AssertionError('complete lifecycle query map is not injective')
    return mapping

def _joint_records(spec):
    (low, high) = native_bounds(spec.w, spec.signed)
    records = []
    for record in product(range(low, high + 1), repeat=spec.n):
        try:
            joint_pack_independent(spec, record)
        except ValueError:
            continue
        records.append(record)
    if len(records) != 1 << spec.storage_qubits:
        raise AssertionError('tiny independent joint family dimension is wrong')
    return records

def _joint_pairs(program, records, length, k):
    (spec, regs) = (program.spec, program.registers)
    (low, high) = native_bounds(spec.w, spec.signed)
    outputs = _outputs(program)
    (pairs, context) = ([], [])
    for record in records:
        packed = joint_pack_independent(spec, record)
        items = range(1 << len(regs['address'])) if program.operation == 'point' else product(range(low, high + 1), repeat=length)
        for item in items:
            initial = write_word(0, regs['memory'], packed)
            if program.operation == 'point':
                initial = write_word(initial, regs['address'], item)
                answer = record[item] % (1 << spec.w) if item < spec.n else 0
            else:
                for (word, value) in zip(regs['query'], item):
                    initial = write_word(initial, word, value % (1 << spec.w))
                answer = exact_knn(record, item, k)
            for fill in range(1 << len(outputs)):
                before = write_word(initial, outputs, fill)
                after = before
                if program.operation == 'point':
                    after = write_word(after, regs['output'], read_word(before, regs['output']) ^ answer)
                else:
                    for ((distance, identifier), id_word, distance_word) in zip(answer, regs['output_ids'], regs['output_distances']):
                        after = write_word(after, id_word, read_word(before, id_word) ^ identifier)
                        after = write_word(after, distance_word, read_word(before, distance_word) ^ distance)
                pairs.append((before, after))
                context.append(record)
    return (pairs, context)

def _joint_compiled_report(spec, operation, kernel, length, k, seed):
    program = build_joint_query(spec, operation, length, k, kernel)
    (encoder, retained, _) = build_joint_encoder(spec)
    lifecycle = build_joint_lifecycle(program)
    if max(program.circuit.n_qubits, lifecycle.circuit.n_qubits) > HARD_DENSE_QUBITS:
        raise AssertionError('joint phase fixture exceeds the hard allocation bound')
    mapping = _physical_query_map(program, lifecycle, encoder)
    if tuple((mapping[wire] for wire in program.registers['memory'])) != retained:
        raise AssertionError('lifecycle retained coordinates differ from the exact encoder')
    external = tuple((wire for (name, register) in program.registers.items() if name != 'memory' for wire in correctness._flatten(register)))
    if any((mapping[wire] < spec.n * spec.w for wire in external)):
        raise AssertionError('already-live query IO was allocated inside raw input capacity')
    (pairs, records) = _joint_pairs(program, _joint_records(spec), length, k)
    outputs = _outputs(program)
    resident_stream = list(compiled_primitives(program.circuit, outputs, relative=True))
    resident = _phase_check(program.circuit.n_qubits, resident_stream, pairs, seed)

    def remap(state):
        return sum(((state >> logical & 1) << physical for (logical, physical) in mapping.items()))
    life_pairs = []
    for ((before, after), record) in zip(pairs, records):
        raw_before = raw_memory(record, spec.w)
        for wire in external:
            raw_before |= (before >> wire & 1) << mapping[wire]
        life_pairs.append((raw_before, remap(after)))
    encoded_stream = list(compiled_primitives(encoder, (), relative=False))
    mapped_query = [(op, *(mapping[wire] for wire in wires)) for (op, *wires) in resident_stream]
    lifecycle_report = _phase_check(lifecycle.circuit.n_qubits, encoded_stream + mapped_query, life_pairs, seed + 1)
    metrics = compiled_metrics(program.circuit, outputs, relative=True)
    if resident['compiled_gates_executed'] != metrics['clifford_t_gates']:
        raise AssertionError('joint compiled stream count differs from reported resources')
    return {'status': 'PASS', 'kernel': kernel, 'operation': operation, 'schema': {'n': spec.n, 'w': spec.w, 'signed': spec.signed, 'residual_bits': spec.residual_bits}, 'window_length': length, 'k': k, 'resident': resident, 'raw_encoder_to_query_lifecycle': lifecycle_report, 'physical_query_map_injective': True, 'external_io_live_before_encoder': True, 'all_output_words_exhausted': True, 'native_queries_exhausted': True, 'invalid_point_addresses_included': operation == 'point' and spec.n & spec.n - 1 != 0, 'relative_phase_certificate': metrics['relative_phase_certificate']}

def run_compiled_checks(seed):
    seed = _seed(seed)
    native = dense_checks(BACKEND, seed)
    reports = []
    for (index, kernel) in enumerate(('PREFIX', 'PREFIX_RESIDUAL')):
        reports.append(_joint_compiled_report(JointPrefixPairSpec(2, 1, True, 1), 'knn', kernel, 1, 2, seed + 10 + 2 * index))
        reports.append(_joint_compiled_report(JointPrefixPairSpec(3, 2, True, 1), 'point', kernel, 1, 1, seed + 20 + 2 * index))
    if len(native) != 4 or len(reports) != 4:
        raise AssertionError('compiled phase fixture coverage is incomplete')
    return {'status': 'PASS', 'backend': BACKEND, 'native_query_reports': native, 'joint_reports': reports, 'phase_sensitive_circuit_executions': len(native) + 2 * len(reports), 'hard_dense_qubit_cap': HARD_DENSE_QUBITS, 'scope': 'bounded_compiled_coherent_queries_and_actual_joint_encoder_lifecycles'}
