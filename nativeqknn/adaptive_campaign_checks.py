from dataclasses import asdict
from .correctness_reference import supports_family

def joint_pack_independent(spec, record):
    schema = {'kind': 'PREFIX', **asdict(spec)}
    pair = {'kind': 'PAIR', 'n': spec.n, 'w': spec.w, 'signed': spec.signed}
    if not supports_family(schema, record) or not supports_family(pair, record):
        raise ValueError('independent joint predicate rejected the record')
    words = tuple((value % (1 << spec.w) for value in record))
    (r, h) = (spec.residual_bits, spec.w - spec.residual_bits)
    return words[0] // (1 << r) + sum((word % (1 << r) << h + group * r for (group, word) in enumerate(words[::2])))
