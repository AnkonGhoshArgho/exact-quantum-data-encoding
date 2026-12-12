import json
import hashlib
from .memory import MemorySpec
from .correctness_reference import exact_knn, native_bounds, packed_memory, raw_memory, read_word, supports_family, write_word

def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':')).encode()

def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()

def _flatten(register):
    if not register:
        return ()
    if isinstance(register[0], int):
        return tuple(register)
    return tuple((wire for word in register for wire in _flatten(word)))

def execute_columns(circuit, initial_states):
    count = len(initial_states)
    if not count:
        return []
    if any((type(state) is not int or state < 0 or state.bit_length() > circuit.n_qubits for state in initial_states)):
        raise ValueError('initial state outside the physical circuit')
    columns = [0] * circuit.n_qubits
    for (branch, state) in enumerate(initial_states):
        while state:
            lowest = state & -state
            columns[lowest.bit_length() - 1] |= 1 << branch
            state ^= lowest
    full = (1 << count) - 1
    for gate in circuit.gates:
        op = gate[0]
        if op == 'x':
            columns[gate[1]] ^= full
        elif op == 'cx':
            columns[gate[2]] ^= columns[gate[1]]
        elif op == 'ccx':
            columns[gate[3]] ^= columns[gate[1]] & columns[gate[2]]
        else:
            raise ValueError(f'uncertified gate: {op}')
    return columns

def columns_to_state(columns, branch):
    return sum(((column >> branch & 1) << wire for (wire, column) in enumerate(columns)))

def assert_basis_batch(circuit, witnesses):
    actual = execute_columns(circuit, [item[0] for item in witnesses])
    expected = [0] * circuit.n_qubits
    for (branch, (_, state, _)) in enumerate(witnesses):
        while state:
            lowest = state & -state
            expected[lowest.bit_length() - 1] |= 1 << branch
            state ^= lowest
    for (wire, (got, want)) in enumerate(zip(actual, expected)):
        mismatch = got ^ want
        if mismatch:
            branch = (mismatch & -mismatch).bit_length() - 1
            (initial, answer, context) = witnesses[branch]
            error = AssertionError(f'full-state mismatch on physical wire {wire}')
            error.witness = {'initial_hex': hex(initial), 'expected_hex': hex(answer), 'actual_hex': hex(columns_to_state(actual, branch)), 'first_bad_wire': wire, 'context': context}
            raise error
    return actual

def _schema(spec):
    return {key: value for (key, value) in spec.schema_json().items() if key in ('kind', 'n', 'w', 'signed', 'exceptions', 'residual_bits')}

def _memory_spec(schema):
    return MemorySpec(schema['kind'], schema['n'], schema['w'], schema['signed'], exceptions=tuple(schema.get('exceptions', ())), residual_bits=schema.get('residual_bits'))

def _query_values(job, values):
    queries = list(job.get('queries') or [])
    if not job.get('exhaustive_queries', False):
        length = job['window_length']
        queries += [values[i:i + length] for i in range(len(values) - length + 1)]
        (low, high) = native_bounds(job['schema']['w'], job['schema']['signed'])
        queries += [[low] * length, [high] * length, [low if bit % 2 else high for bit in range(length)]]
    return list(dict.fromkeys((tuple(query) for query in queries)))

def _output_targets(program, pattern):
    names = ('output',) if program.operation == 'point' else ('output_ids', 'output_distances')
    outputs = tuple((wire for name in names for wire in _flatten(program.registers[name])))
    if pattern == 0:
        bits = 0
    elif pattern == 1:
        bits = (1 << len(outputs)) - 1
    else:
        bits = sum((bit % 2 << bit for bit in range(len(outputs))))
    return (outputs, bits)

def _witnesses(program, job):
    (regs, resident) = (program.registers, _schema(program.spec))
    for (dataset_index, values) in enumerate(job['datasets']):
        if not supports_family(job['schema'], values):
            raise AssertionError('case generator violated its declared family')
        state = write_word(0, regs['memory'], packed_memory(resident, values))
        items = range(1 << len(regs['address'])) if program.operation == 'point' else _query_values(job, values)
        for query in items:
            initial = state
            if program.operation == 'point':
                initial = write_word(initial, regs['address'], query)
                answer = values[query] & (1 << program.spec.w) - 1 if query < len(values) else 0
            else:
                for (word, value) in zip(regs['query'], query):
                    initial = write_word(initial, word, value & (1 << program.spec.w) - 1)
                answer = exact_knn(values, query, job['k'])
            for pattern in range(3):
                (wires, target) = _output_targets(program, pattern)
                start = write_word(initial, wires, target)
                expected = start
                if program.operation == 'point':
                    expected = write_word(expected, regs['output'], read_word(start, regs['output']) ^ answer)
                else:
                    for ((distance, identifier), out_id, out_distance) in zip(answer, regs['output_ids'], regs['output_distances']):
                        expected = write_word(expected, out_id, read_word(start, out_id) ^ identifier)
                        expected = write_word(expected, out_distance, read_word(start, out_distance) ^ distance)
                yield (start, expected, {'dataset_index': dataset_index, 'values': values, 'query_or_address': query, 'output_pattern': pattern})

def _remap_witness(lifecycle, program, witness, values):
    (initial, expected, context) = witness
    life_initial = raw_memory(values, program.spec.w)
    life_expected = 0
    for (name, old) in program.registers.items():
        (old_wires, new_wires) = (_flatten(old), _flatten(lifecycle.registers[name]))
        if name != 'memory':
            life_initial = write_word(life_initial, new_wires, read_word(initial, old_wires))
        life_expected = write_word(life_expected, new_wires, read_word(expected, old_wires))
    return (life_initial, life_expected, context)
