from __future__ import annotations
from dataclasses import dataclass
from .ir import Circuit
from .memory import MemorySpec, build_encoder, emit_point_xor, emit_word_xor
from .arithmetic import squared_difference_add
from .selection import topk_xor

@dataclass
class Program:
    circuit: Circuit
    spec: MemorySpec
    operation: str
    registers: dict
    metadata: dict

def _raw_view(c, spec, memory, decompress):
    if not decompress:
        return (spec, memory, (), ())
    raw = c.alloc(spec.n * spec.w, 'reconstructed_full_table')
    start = len(c.gates)
    for i in range(spec.n):
        emit_word_xor(c, spec, memory, i, raw[i * spec.w:(i + 1) * spec.w])
    load = tuple(c.gates[start:])
    return (MemorySpec(kind='RAW', n=spec.n, w=spec.w, signed=spec.signed), raw, raw, load)

def build_point(spec: MemorySpec, decompress=False):
    c = Circuit()
    memory = c.alloc(spec.storage_qubits, 'memory')
    address = c.alloc((spec.n - 1).bit_length(), 'address')
    out = c.alloc(spec.w, 'output')
    (view, vmemory, temporary, load) = _raw_view(c, spec, memory, decompress)
    emit_point_xor(c, view, vmemory, address, out)
    if temporary:
        c.extend(reversed(load))
        c.free(temporary)
    return Program(c, spec, 'point', {'memory': memory, 'address': address, 'output': out}, {'invalid_address': 'xor_zero', 'arbitrary_output': True, 'decompress_full_table': bool(decompress), 'workspace_clean': True})

def build_knn(spec: MemorySpec, window_length: int, k: int, decompress=False):
    if not isinstance(window_length, int) or not 1 <= window_length <= spec.n:
        raise ValueError('window_length must be within the series')
    count = spec.n - window_length + 1
    if not isinstance(k, int) or not 1 <= k <= count:
        raise ValueError('k must be within the number of valid windows')
    maximum = window_length * ((1 << spec.w) - 1) ** 2
    dw = max(1, maximum.bit_length())
    iw = max(1, (count - 1).bit_length())
    c = Circuit()
    memory = c.alloc(spec.storage_qubits, 'memory')
    query = tuple((c.alloc(spec.w, f'query_{j}') for j in range(window_length)))
    out_ids = tuple((c.alloc(iw, f'neighbor_id_{j}') for j in range(k)))
    out_distances = tuple((c.alloc(dw, f'neighbor_distance_{j}') for j in range(k)))
    (view, vmemory, temporary, load) = _raw_view(c, spec, memory, decompress)
    distances = tuple((c.alloc(dw, f'distance_{i}') for i in range(count)))
    sample = c.alloc(spec.w, 'sample')
    compute_start = len(c.gates)
    capacity = 1 << (spec.n - 1).bit_length()
    order = [i ^ i >> 1 for i in range(capacity) if i ^ i >> 1 < spec.n]
    previous = set()
    decode_cx = 0
    for t in order:
        probe = Circuit()
        pmem = probe.alloc(view.storage_qubits)
        pout = probe.alloc(view.w)
        emit_word_xor(probe, view, pmem, t, pout)
        current = set()
        for (op, source, target) in probe.gates:
            if op != 'cx':
                raise AssertionError('streaming decoder requires XOR-linear words')
            term = (vmemory[source], sample[target - len(pmem)])
            current.symmetric_difference_update((term,))
        changed = previous.symmetric_difference(current)
        for (source, target) in sorted(changed):
            c.cx(source, target)
        decode_cx += len(changed)
        for i in range(max(0, t - window_length + 1), min(t, count - 1) + 1):
            squared_difference_add(c, sample, query[t - i], distances[i], signed=spec.signed)
        previous = current
    for (source, target) in sorted(previous):
        c.cx(source, target)
    decode_cx += len(previous)
    distance_computation = tuple(c.gates[compute_start:])
    c.free(sample)
    topk_xor(c, distances, out_ids, out_distances)
    c.extend(reversed(distance_computation))
    for acc in distances:
        c.free(acc)
    if temporary:
        c.extend(reversed(load))
        c.free(temporary)
    return Program(c, spec, 'knn', {'memory': memory, 'query': query, 'output_ids': out_ids, 'output_distances': out_distances}, {'window_length': window_length, 'k': k, 'valid_windows': count, 'distance': 'squared_euclidean_original_integer_samples', 'distance_maximum': maximum, 'distance_width': dw, 'tie_order': ['distance', 'original_start_id'], 'selection': 'deterministic_reversible_batcher_bitonic', 'sample_order': order, 'overlap_scheduling': 'sample_centric_shared_by_all_methods', 'decoder': 'incremental_xor_linear_gray_walk', 'forward_decoder_cx': decode_cx, 'algorithmic_failure_probability': 0, 'arbitrary_output': True, 'workspace_clean': True, 'decompress_full_table': bool(decompress)})

def build_lifecycle(program: Program):
    (c, packed, cleared) = build_encoder(program.spec)

    def flatten(value):
        if not value:
            return ()
        if isinstance(value[0], int):
            return value
        return tuple((q for item in value for q in flatten(item)))
    external = sorted({q for (name, reg) in program.registers.items() if name != 'memory' for q in flatten(reg)})
    physical_external = c.alloc(len(external), 'external_inputs_outputs')
    encoder_peak_with_io = c.n_qubits
    mapping = list(packed) + [None] * (program.circuit.n_qubits - len(packed))
    for (old, new) in zip(external, physical_external):
        mapping[old] = new
    c.free(cleared)
    scratch = [old for old in range(len(packed), len(mapping)) if mapping[old] is None]
    for (old, new) in zip(scratch, c.alloc(len(scratch), 'query_workspace')):
        mapping[old] = new
    c.extend(((op, *(mapping[q] for q in wires)) for (op, *wires) in program.circuit.gates))

    def remap(value):
        if not value:
            return ()
        if isinstance(value[0], int):
            return tuple((mapping[q] for q in value))
        return tuple((remap(item) for item in value))
    regs = {name: remap(reg) for (name, reg) in program.registers.items()}
    return Program(c, program.spec, program.operation, regs, program.metadata | {'includes_encoder': True, 'raw_input': tuple(range(program.spec.n * program.spec.w)), 'encoder_peak_with_external_io': encoder_peak_with_io, 'cleared_input_positions': tuple(cleared)})

def build_raw_reencode(spec: MemorySpec, operation, window_length=1, k=1):
    candidate = build_point(spec) if operation == 'point' else build_knn(spec, window_length, k)
    result = build_lifecycle(candidate)
    (encoder, _, _) = build_encoder(spec)
    result.circuit.extend(reversed(encoder.gates))
    raw = MemorySpec(kind='RAW', n=spec.n, w=spec.w, signed=spec.signed)
    return Program(result.circuit, raw, operation, result.registers | {'memory': tuple(range(spec.n * spec.w))}, result.metadata | {'raw_memory_restored': True, 'query_includes_encoder_and_decoder': True, 'family_spec': spec.schema_json()})
