from __future__ import annotations
import random
from .ir import Circuit, get, put, register_mask
from .memory import MemorySpec, build_encoder
from .system import build_lifecycle

def reference_knn(values, query, k):
    records = [(sum(((values[i + j] - q) ** 2 for (j, q) in enumerate(query))), i) for i in range(len(values) - len(query) + 1)]
    return sorted(records)[:k]

def raw_state(values, width):
    mask = (1 << width) - 1
    return sum(((value & mask) << i * width for (i, value) in enumerate(values)))

def encoded_state(spec, values, memory):
    encoded = spec.encode_values(values)
    return put(0, memory, sum((int(v) << j for (j, v) in enumerate(encoded))))

def verify_encoder(spec, values):
    (c, packed, cleared) = build_encoder(spec)
    initial = raw_state(values, spec.w)
    result = c.run_basis(initial)
    expected_bits = spec.encode_values(values)
    expected = put(0, packed, sum((int(v) << j for (j, v) in enumerate(expected_bits))))
    if result != expected or get(result, cleared):
        raise AssertionError('encoder did not clear raw redundancy exactly')
    inverse = Circuit()
    inverse.alloc(c.n_qubits)
    inverse.extend(reversed(c.gates))
    if inverse.run_basis(result) != initial:
        raise AssertionError('encoder inverse failed')
    if tuple(spec.decode_values(expected_bits)) != tuple(values):
        raise AssertionError('serialized reference codec is not lossless')
    return c.metrics()

def validate_program(program, values, samples=4, seed=701):
    (spec, c, regs) = (program.spec, program.circuit, program.registers)
    family = program.metadata.get('family_spec')
    if family:
        promised = MemorySpec(family['kind'], family['n'], family['w'], family['signed'], exceptions=tuple(family.get('exceptions', ())), residual_bits=family.get('residual_bits'))
        if not promised.supports(values):
            raise ValueError('validation input is outside the declared raw-control family')
    rng = random.Random(seed)
    memory = encoded_state(spec, values, regs['memory'])
    encoder_metrics = verify_encoder(spec, values)
    mask = (1 << spec.w) - 1
    inputs = []
    expected_states = {}
    if program.operation == 'point':
        addresses = list(range(1 << len(regs['address'])))
        for address in addresses:
            for y in (0, mask):
                initial = put(put(memory, regs['address'], address), regs['output'], y)
                answer = values[address] & mask if address < spec.n else 0
                expected = put(initial, regs['output'], y ^ answer)
                expected_states[initial] = expected
                inputs.append((initial, expected))
    else:
        length = program.metadata['window_length']
        low = -(1 << spec.w - 1) if spec.signed else 0
        high = (1 << spec.w - (1 if spec.signed else 0)) - 1
        queries = [list(values[:length]), [low] * length, [high] * length]
        queries += [[rng.randint(low, high) for _ in range(length)] for _ in range(max(0, samples - len(queries)))]
        for (index, query) in enumerate(queries):
            initial = memory
            for (reg, q) in zip(regs['query'], query):
                initial = put(initial, reg, q & mask)
            for reg in (*regs['output_ids'], *regs['output_distances']):
                initial = put(initial, reg, rng.randrange(1 << len(reg)) if index else 0)
            expected = initial
            for ((distance, identifier), oi, od) in zip(reference_knn(values, query, program.metadata['k']), regs['output_ids'], regs['output_distances']):
                expected = put(expected, oi, get(initial, oi) ^ identifier)
                expected = put(expected, od, get(initial, od) ^ distance)
            expected_states[initial] = expected
            inputs.append((initial, expected))
    for (initial, expected) in inputs:
        actual = c.run_basis(initial)
        if actual != expected:
            raise AssertionError(f'{program.operation} output/input/workspace failure: {actual ^ expected:#x}')
    chosen = list(expected_states.items())[:4]
    amplitudes = (1, 1j, -1, -1j)
    coherent = {initial: amplitudes[j] for (j, (initial, _)) in enumerate(chosen)}
    expected_coherent = {expected: amplitudes[j] for (j, (_, expected)) in enumerate(chosen)}
    if c.run_sparse(coherent) != expected_coherent:
        raise AssertionError('coherent query/phase check failed')
    lifecycle = build_lifecycle(program)
    (initial, expected) = inputs[0]
    raw = raw_state(values, spec.w)
    life_initial = raw
    life_expected = 0

    def pairs(old, new):
        if not old:
            return []
        if isinstance(old[0], int):
            return [(old, new)]
        return [pair for (a, b) in zip(old, new) for pair in pairs(a, b)]
    for (name, old) in regs.items():
        new = lifecycle.registers[name]
        for (oldreg, newreg) in pairs(old, new):
            if name != 'memory':
                life_initial = put(life_initial, newreg, get(initial, oldreg))
            life_expected = put(life_expected, newreg, get(expected, oldreg))
    if lifecycle.circuit.run_basis(life_initial) != life_expected:
        raise AssertionError('RAW encoder-to-query lifecycle or cleanup failed')
    return {'status': 'PASS', 'basis_queries': len(inputs), 'coherent_query_branches': len(chosen), 'raw_lifecycle_checks': 1, 'all_workspace_checked': True, 'encoder': encoder_metrics, 'lifecycle_qubits': lifecycle.circuit.n_qubits}
