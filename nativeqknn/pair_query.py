from __future__ import annotations
from .arithmetic import add_into
from .ir import Circuit
from .memory import MemorySpec, emit_word_xor
from .residual_arithmetic import multiply_add, signed_add_into
from .selection import topk_xor
from .system import Program, build_knn

def _extended_xor(c, source, target, signed):
    for (bit, wire) in enumerate(target):
        if bit < len(source):
            c.cx(source[bit], wire)
        elif signed:
            c.cx(source[-1], wire)

def _window_groups(n, grouped_pairs):
    if not grouped_pairs:
        return tuple(((index, (index,)) for index in range(n)))
    return tuple(((index, tuple(range(index, min(index + 2, n)))) for index in range(0, n, 2)))

def build_polynomial_knn(spec: MemorySpec, window_length: int, k: int, grouped_pairs: bool=False) -> Program:
    if not isinstance(grouped_pairs, bool):
        raise ValueError('grouped_pairs must be Boolean')
    if grouped_pairs and spec.kind not in ('RAW', 'PAIR'):
        raise ValueError('grouped pairs require RAW or PAIR memory')
    if type(window_length) is not int or not 1 <= window_length <= spec.n:
        raise ValueError('window_length must be within the original series')
    count = spec.n - window_length + 1
    if type(k) is not int or not 1 <= k <= count:
        raise ValueError('k must be within the number of original stride-one windows')
    maximum = window_length * ((1 << spec.w) - 1) ** 2
    dw = max(1, maximum.bit_length())
    iw = max(1, (count - 1).bit_length())
    circuit = Circuit()
    memory = circuit.alloc(spec.storage_qubits, 'memory')
    query = tuple((circuit.alloc(spec.w, f'query_{j}') for j in range(window_length)))
    output_ids = tuple((circuit.alloc(iw, f'neighbor_id_{j}') for j in range(k)))
    output_distances = tuple((circuit.alloc(dw, f'neighbor_distance_{j}') for j in range(k)))
    distances = tuple((circuit.alloc(dw, f'distance_{i}') for i in range(count)))
    compute_start = len(circuit.gates)
    query_norm = circuit.alloc(dw, 'shared_query_squared_norm')
    norm_start = len(circuit.gates)
    for word in query:
        multiply_add(circuit, word, word, query_norm, left_signed=spec.signed, right_signed=spec.signed)
    norm_computation = tuple(circuit.gates[norm_start:])
    for distance in distances:
        for (source, target) in zip(query_norm, distance):
            circuit.cx(source, target)
    circuit.extend(reversed(norm_computation))
    circuit.free(query_norm)
    pair_sums = []
    sums_start = len(circuit.gates)
    if grouped_pairs:
        for j in range(window_length - 1):
            total = circuit.alloc(spec.w + 1, f'adjacent_query_sum_{j}')
            _extended_xor(circuit, query[j], total, spec.signed)
            signed_add_into(circuit, query[j + 1], total, signed=spec.signed)
            pair_sums.append(total)
    sum_preparation = tuple(circuit.gates[sums_start:])
    sample = circuit.alloc(spec.w, 'current_original_representative')
    square = circuit.alloc(dw, 'streamed_representative_square')
    groups = _window_groups(spec.n, grouped_pairs)
    for (representative, members) in groups:
        load_start = len(circuit.gates)
        emit_word_xor(circuit, spec, memory, representative, sample)
        load = tuple(circuit.gates[load_start:])
        square_start = len(circuit.gates)
        multiply_add(circuit, sample, sample, square, left_signed=spec.signed, right_signed=spec.signed)
        square_computation = tuple(circuit.gates[square_start:])
        for (i, distance) in enumerate(distances):
            positions = tuple((t - i for t in members if i <= t < i + window_length))
            multiplicity = len(positions)
            if not multiplicity:
                continue
            if multiplicity == 1:
                add_into(circuit, square, distance)
                summed_query = query[positions[0]]
            else:
                add_into(circuit, square[:-1], distance[1:])
                summed_query = pair_sums[positions[0]]
            multiply_add(circuit, sample, summed_query, distance, left_signed=spec.signed, right_signed=spec.signed, shift=1, subtract=True)
        circuit.extend(reversed(square_computation))
        circuit.extend(reversed(load))
    circuit.free(square)
    circuit.free(sample)
    circuit.extend(reversed(sum_preparation))
    for total in reversed(pair_sums):
        circuit.free(total)
    distance_computation = tuple(circuit.gates[compute_start:])
    topk_xor(circuit, distances, output_ids, output_distances)
    circuit.extend(reversed(distance_computation))
    for distance in reversed(distances):
        circuit.free(distance)
    family = MemorySpec('PAIR', spec.n, spec.w, signed=spec.signed) if grouped_pairs else spec
    return Program(circuit, spec, 'knn', {'memory': memory, 'query': query, 'output_ids': output_ids, 'output_distances': output_distances}, {'window_length': window_length, 'k': k, 'valid_windows': count, 'all_stride_one_windows': True, 'distance': 'squared_euclidean_original_integer_samples', 'distance_maximum': maximum, 'distance_width': dw, 'tie_order': ['distance', 'original_start_id'], 'selection': 'deterministic_reversible_batcher_bitonic', 'algorithmic_failure_probability': 0, 'arbitrary_output': True, 'workspace_clean': True, 'decompress_full_table': False, 'arithmetic': 'exact_modular_norm_dot_identity', 'arithmetic_kernel': 'grouped_pair_sufficient_statistics' if grouped_pairs else 'norm_dot_full_width', 'grouped_pairs': grouped_pairs, 'representative_groups': len(groups), 'dot_products': sum((any((i <= t < i + window_length for t in members)) for i in range(count) for (_, members) in groups)), 'independent_window_features_max': max((sum((any((i <= t < i + window_length for t in members)) for (_, members) in groups)) for i in range(count))), 'query_norm_computed_once': True, 'adjacent_query_sum_count': len(pair_sums), 'representative_square_cache': 'one_streamed_full_distance_word', 'family_spec': family.schema_json(), 'raw_resident_pair_promise': grouped_pairs and spec.kind == 'RAW'})

def build_pair_knn(spec: MemorySpec, window_length: int, k: int, grouped: bool=True) -> Program:
    if grouped:
        return build_polynomial_knn(spec, window_length, k, grouped_pairs=True)
    return build_knn(spec, window_length, k)
