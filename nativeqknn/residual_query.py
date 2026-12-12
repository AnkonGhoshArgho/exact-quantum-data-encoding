from __future__ import annotations
from .arithmetic import add_into
from .ir import Circuit
from .memory import MemorySpec
from .residual_arithmetic import add_constant_into, multiply_add, residual_term_add, signed_add_into
from .selection import topk_xor
from .system import Program, build_knn

def score_bounds(native_width, residual_bits, window_length):
    if type(native_width) is not int or native_width < 1 or type(residual_bits) is not int or (not 0 <= residual_bits <= native_width):
        raise ValueError('invalid native or residual width')
    if type(window_length) is not int or window_length < 1:
        raise ValueError('positive integer window length required')
    (maximum, residual_max) = ((1 << native_width) - 1, (1 << residual_bits) - 1)
    offset = window_length * (2 * maximum * residual_max - residual_max ** 2)
    return {'offset': offset, 'score_maximum': 2 * offset, 'score_width': max(1, (2 * offset).bit_length()), 'distance_maximum': window_length * maximum ** 2, 'distance_width': max(1, (window_length * maximum ** 2).bit_length()), 'residual_maximum': residual_max}

def build_residual_knn(spec: MemorySpec, window_length: int, k: int):
    if spec.kind != 'PREFIX':
        raise ValueError('direct residual kernel requires PREFIX storage')
    if type(window_length) is not int or not 1 <= window_length <= spec.n:
        raise ValueError('window length must be within the series')
    count = spec.n - window_length + 1
    if type(k) is not int or not 1 <= k <= count:
        raise ValueError('k must be within the valid window count')
    (r, h) = (int(spec.residual_bits), spec.prefix_bits)
    if spec.signed and r == spec.w:
        prior = build_knn(spec, window_length, k)
        prior.metadata |= {'arithmetic_kernel': 'full_width_fallback_signed_full_residual', 'residual_optimization_applied': False, 'fallback_reason': 'signed full-width residual has no sign prefix'}
        return prior
    bounds = score_bounds(spec.w, r, window_length)
    (sw, dw, offset) = (bounds['score_width'], bounds['distance_width'], bounds['offset'])
    iw = max(1, (count - 1).bit_length())
    c = Circuit()
    memory = c.alloc(spec.storage_qubits, 'memory')
    query = tuple((c.alloc(spec.w, f'query_{j}') for j in range(window_length)))
    out_ids = tuple((c.alloc(iw, f'neighbor_id_{j}') for j in range(k)))
    out_distances = tuple((c.alloc(dw, f'neighbor_distance_{j}') for j in range(k)))
    scores = tuple((c.alloc(sw, f'exact_rank_score_{i}') for i in range(count)))
    common = c.alloc(dw, 'common_base_query_norm')
    start = len(c.gates)
    for score in scores:
        for (bit, wire) in enumerate(score):
            if offset >> bit & 1:
                c.x(wire)
    for j in range(window_length):
        t = c.alloc(spec.w + 1, 'signed_base_minus_query')
        prepare_start = len(c.gates)
        for bit in range(h):
            c.cx(memory[bit], t[r + bit])
        if spec.signed:
            c.cx(memory[h - 1], t[-1])
        signed_add_into(c, query[j], t, signed=spec.signed, subtract=True)
        preparation = tuple(c.gates[prepare_start:])
        multiply_add(c, t, t, common, left_signed=True, right_signed=True)
        for (i, score) in enumerate(scores):
            residual = memory[h + (i + j) * r:h + (i + j + 1) * r]
            residual_term_add(c, residual, t, score)
        c.extend(reversed(preparation))
        c.free(t)
    computation = tuple(c.gates[start:])
    translate_start = len(c.gates)
    add_constant_into(c, -offset, common)
    common_translation = tuple(c.gates[translate_start:])

    def restore_distance(builder, score, output):
        extension = builder.alloc(max(0, dw - len(score)), 'selected_distance_extension')
        restored = tuple(score[:dw]) + tuple(extension)
        prepare = len(builder.gates)
        add_into(builder, common, restored)
        restore = tuple(builder.gates[prepare:])
        for (source, target) in zip(restored, output):
            builder.cx(source, target)
        builder.extend(reversed(restore))
        builder.free(extension)
    topk_xor(c, scores, out_ids, out_distances, distance_transform=restore_distance)
    c.extend(reversed(common_translation))
    c.extend(reversed(computation))
    c.free(common)
    for score in scores:
        c.free(score)
    return Program(c, spec, 'knn', {'memory': memory, 'query': query, 'output_ids': out_ids, 'output_distances': out_distances}, {'window_length': window_length, 'k': k, 'valid_windows': count, 'distance': 'squared_euclidean_original_integer_samples', 'distance_maximum': bounds['distance_maximum'], 'distance_width': dw, 'rank_score_width': sw, 'rank_score_offset': offset, 'rank_score_maximum': bounds['score_maximum'], 'arithmetic_kernel': 'factored_narrow_residual_common_norm', 'residual_optimization_applied': True, 'common_norm_computations': window_length, 'mixed_multiplication_residual_width': r, 'tie_order': ['distance', 'original_start_id'], 'selection': 'deterministic_reversible_batcher_bitonic', 'distance_restoration': 'inside_one_sort_compute_copy_uncompute', 'distance_restoration_workspace': 'sorted_score_in_place_with_clean_high_extension', 'shared_norm_translation': 'C_minus_public_K_before_sort_reversed_after_sort', 'algorithmic_failure_probability': 0, 'arbitrary_output': True, 'workspace_clean': True, 'decompress_full_table': False})
