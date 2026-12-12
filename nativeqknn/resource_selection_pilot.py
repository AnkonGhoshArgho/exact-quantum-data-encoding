from __future__ import annotations
from contextlib import contextmanager
from .arithmetic import unsigned_lt_xor
from .selection import _controlled_swap, bitonic_schedule, id_width

def odd_even_schedule(count):
    if count < 1 or count & count - 1:
        raise ValueError('odd-even schedule requires a power of two')

    def merge(start, length, stride):
        doubled = stride * 2
        if doubled < length:
            yield from merge(start, length, doubled)
            yield from merge(start + stride, length, doubled)
            for left in range(start + stride, start + length - stride, doubled):
                yield (left, left + stride, True)
        else:
            yield (start, start + stride, True)

    def sort(start, length):
        if length > 1:
            half = length // 2
            yield from sort(start, half)
            yield from sort(start + half, half)
            yield from merge(start, length, 1)
    yield from sort(0, count)

def prefix_dependency_cone(schedule, k):
    if type(k) is not int or k < 1:
        raise ValueError('positive prefix length required')
    needed = set(range(k))
    kept = []
    for step in reversed(tuple(schedule)):
        (left, right, _) = step
        if left in needed or right in needed:
            kept.append(step)
            needed.update((left, right))
    return tuple(reversed(kept))

def _topk_inplace(c, distances, outputs_ids, outputs_distances, distance_transform=None, *, network='odd_even', prune=True):
    distances = [tuple(word) for word in distances]
    outputs_ids = [tuple(word) for word in outputs_ids]
    outputs_distances = [tuple(word) for word in outputs_distances]
    if not distances or not distances[0]:
        raise ValueError('nonempty candidate distances are required')
    (count, width) = (len(distances), len(distances[0]))
    ids = id_width(count)
    k = len(outputs_ids)
    if not 1 <= k <= count or len(outputs_distances) != k:
        raise ValueError('top-k output count is invalid')
    if any((len(word) != width for word in distances)):
        raise ValueError('distance register widths differ')
    if distance_transform is None and any((len(word) != width for word in outputs_distances)):
        raise ValueError('distance output widths differ without a coherent transform')
    if any((not word for word in outputs_distances)):
        raise ValueError('distance outputs must be nonempty')
    if any((len(word) != ids for word in outputs_ids)):
        raise ValueError('ID output width differs from candidate ID width')
    all_wires = [q for word in distances + outputs_ids + outputs_distances for q in word]
    if len(set(all_wires)) != len(all_wires):
        raise ValueError('selection input/output registers overlap')
    capacity = 1 << (count - 1).bit_length()
    invalid_width = int(capacity != count)
    (allocated, records) = ([], [])
    for position in range(capacity):
        label = c.alloc(ids + invalid_width, 'pilot sorting metadata')
        allocated.append(label)
        if position < count:
            word = distances[position]
        else:
            word = c.alloc(width, 'pilot padded distance')
            allocated.append(word)
        records.append(label[:ids] + word + label[ids:])
    init_start = len(c.gates)
    for (position, record) in enumerate(records):
        for bit in range(ids):
            if position >> bit & 1:
                c.x(record[bit])
        if position >= count:
            c.x(record[-1])
    initialization = tuple(c.gates[init_start:])
    if network == 'odd_even':
        schedule = tuple(odd_even_schedule(capacity))
    elif network == 'bitonic':
        schedule = tuple(bitonic_schedule(capacity))
    else:
        raise ValueError('unknown sorting network')
    if prune:
        schedule = prefix_dependency_cone(schedule, k)
    decisions = []
    start = len(c.gates)
    for (left, right, ascending) in schedule:
        flag = c.alloc(1, 'pilot retained sorting decision')
        decisions.append(flag)
        if ascending:
            unsigned_lt_xor(c, records[right], records[left], flag[0])
        else:
            unsigned_lt_xor(c, records[left], records[right], flag[0])
        _controlled_swap(c, flag[0], records[left], records[right])
    sorting = tuple(c.gates[start:])
    for rank in range(k):
        for (source, target) in zip(records[rank][:ids], outputs_ids[rank]):
            c.cx(source, target)
        if distance_transform is None:
            for (source, target) in zip(records[rank][ids:ids + width], outputs_distances[rank]):
                c.cx(source, target)
        else:
            score = records[rank][ids:ids + width]
            transform_start = len(c.gates)
            distance_transform(c, score, outputs_distances[rank])
            forbidden = set((q for record in records for q in record)) - set(score)
            if any((forbidden.intersection(gate[1:]) for gate in c.gates[transform_start:])):
                raise ValueError('in-place distance transform accessed another sorting-record wire')
    c.extend(reversed(sorting))
    for flag in reversed(decisions):
        c.free(flag)
    c.extend(reversed(initialization))
    for register in reversed(allocated):
        c.free(register)

def topk_inplace_bitonic_xor(c, distances, outputs_ids, outputs_distances, distance_transform=None):
    return _topk_inplace(c, distances, outputs_ids, outputs_distances, distance_transform, network='bitonic', prune=False)

def topk_inplace_bitonic_pruned_xor(c, distances, outputs_ids, outputs_distances, distance_transform=None):
    return _topk_inplace(c, distances, outputs_ids, outputs_distances, distance_transform, network='bitonic', prune=True)

def topk_inplace_oddeven_xor(c, distances, outputs_ids, outputs_distances, distance_transform=None):
    return _topk_inplace(c, distances, outputs_ids, outputs_distances, distance_transform, network='odd_even', prune=False)

def topk_inplace_oddeven_pruned_xor(c, distances, outputs_ids, outputs_distances, distance_transform=None):
    return _topk_inplace(c, distances, outputs_ids, outputs_distances, distance_transform, network='odd_even', prune=True)
TOPK_VARIANTS = {'inplace_bitonic': topk_inplace_bitonic_xor, 'inplace_bitonic_pruned': topk_inplace_bitonic_pruned_xor, 'inplace_odd_even': topk_inplace_oddeven_xor, 'pruned_odd_even': topk_inplace_oddeven_pruned_xor}

@contextmanager
def selection_optimization(mode='baseline'):
    if mode == 'baseline':
        yield
        return
    if mode not in TOPK_VARIANTS:
        raise ValueError(f'unknown selection optimization: {mode}')
    from . import pair_query, residual_query, selection, system
    modules = (selection, system, residual_query, pair_query)
    previous = [(module, module.topk_xor) for module in modules]
    try:
        for module in modules:
            module.topk_xor = TOPK_VARIANTS[mode]
        yield
    finally:
        for (module, original) in previous:
            module.topk_xor = original
