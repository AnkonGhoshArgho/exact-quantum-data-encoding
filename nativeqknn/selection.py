from __future__ import annotations
from .arithmetic import unsigned_lt_xor

def id_width(count):
    if count < 1:
        raise ValueError('at least one candidate is required')
    return max(1, (count - 1).bit_length())

def bitonic_schedule(count):
    if count < 1 or count & count - 1:
        raise ValueError('bitonic schedule requires a power of two')
    span = 2
    while span <= count:
        stride = span // 2
        while stride:
            for left in range(count):
                right = left ^ stride
                if right > left:
                    yield (left, right, left & span == 0)
            stride //= 2
        span *= 2

def _controlled_swap(c, flag, left, right):
    for (a, b) in zip(left, right):
        c.cx(b, a)
        c.ccx(flag, a, b)
        c.cx(b, a)

def topk_xor(c, distances, outputs_ids, outputs_distances, distance_transform=None):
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
    records = [c.alloc(ids + width + 1, f'sort record {i}') for i in range(capacity)]
    init_start = len(c.gates)
    for (i, word) in enumerate(records):
        for j in range(ids):
            if i >> j & 1:
                c.x(word[j])
        if i < count:
            for (source, target) in zip(distances[i], word[ids:ids + width]):
                c.cx(source, target)
        else:
            c.x(word[-1])
    initialization = list(c.gates[init_start:])
    decisions = []
    network_start = len(c.gates)
    for (left, right, ascending) in bitonic_schedule(capacity):
        flag = c.alloc(1, 'retained sorting decision')
        decisions.append(flag)
        if ascending:
            unsigned_lt_xor(c, records[right], records[left], flag[0])
        else:
            unsigned_lt_xor(c, records[left], records[right], flag[0])
        _controlled_swap(c, flag[0], records[left], records[right])
    network = list(c.gates[network_start:])
    for rank in range(k):
        for (source, target) in zip(records[rank][:ids], outputs_ids[rank]):
            c.cx(source, target)
        if distance_transform is None:
            for (source, target) in zip(records[rank][ids:ids + width], outputs_distances[rank]):
                c.cx(source, target)
        else:
            distance_transform(c, records[rank][ids:ids + width], outputs_distances[rank])
    c.extend(reversed(network))
    for flag in reversed(decisions):
        c.free(flag)
    c.extend(reversed(initialization))
    for record in reversed(records):
        c.free(record)
