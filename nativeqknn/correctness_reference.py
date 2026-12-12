from __future__ import annotations

def _integer(value, label):
    if type(value) is not int:
        raise ValueError(f'{label} must be an integer, excluding bool')
    return value

def native_bounds(w, signed):
    _integer(w, 'width')
    if w < 1 or type(signed) is not bool:
        raise ValueError('positive width and explicit boolean signedness required')
    if signed:
        return (-(1 << w - 1), (1 << w - 1) - 1)
    return (0, (1 << w) - 1)

def _schema(schema):
    if not isinstance(schema, dict):
        raise ValueError('schema must be a plain dictionary')
    kind = schema.get('kind')
    if kind not in ('RAW', 'PREFIX', 'PAIR', 'GF2_ADDRESS_AFFINE', 'GF2_PIVOT'):
        raise ValueError('unknown family')
    (n, w, signed) = (schema.get('n'), schema.get('w'), schema.get('signed'))
    _integer(n, 'record length')
    native_bounds(w, signed)
    if n < 1:
        raise ValueError('record length must be positive')
    residual = schema.get('residual_bits')
    exceptions = schema.get('exceptions', ())
    if not isinstance(exceptions, (tuple, list)):
        raise ValueError('exceptions must be a list or tuple')
    exceptions = tuple((_integer(i, 'exception address') for i in exceptions))
    if len(set(exceptions)) != len(exceptions):
        raise ValueError('exception addresses must be distinct')
    exceptions = tuple(sorted(exceptions))
    if kind == 'PREFIX':
        _integer(residual, 'residual width')
        if not 0 <= residual <= w or exceptions:
            raise ValueError('invalid prefix schema')
    elif residual is not None:
        raise ValueError('residual width is only defined for PREFIX')
    if kind.startswith('GF2_'):
        if n & n - 1:
            raise ValueError('GF2 record length must be a power of two')
        pivots = {0, *(1 << bit for bit in range((n - 1).bit_length()))}
        if any((i < 0 or i >= n or i in pivots for i in exceptions)):
            raise ValueError('invalid GF2 exception address')
    elif exceptions:
        raise ValueError('exceptions are only defined for GF2 families')
    return (kind, n, w, signed, residual, exceptions)

def family_dimension_bits(schema):
    (kind, n, w, _, residual, exceptions) = _schema(schema)
    if kind == 'RAW':
        return n * w
    if kind == 'PREFIX':
        return w - residual + n * residual
    if kind == 'PAIR':
        return (n + 1) // 2 * w
    return (1 + (n - 1).bit_length() + len(exceptions)) * w

def _native_words(schema, values):
    (kind, n, w, signed, residual, exceptions) = _schema(schema)
    if not isinstance(values, (tuple, list)) or len(values) != n:
        raise ValueError('native record has the wrong length')
    (low, high) = native_bounds(w, signed)
    native = tuple((_integer(value, 'sample') for value in values))
    if any((value < low or value > high for value in native)):
        raise ValueError('sample is outside the original native range')
    return ((kind, n, w, signed, residual, exceptions), tuple((value % (1 << w) for value in native)))

def _predicted_word(words, address, address_width):
    prediction = words[0]
    for bit in range(address_width):
        if address // (1 << bit) % 2:
            prediction ^= words[1 << bit] ^ words[0]
    return prediction

def supports_family(schema, values):
    try:
        ((kind, n, w, _, residual, exceptions), words) = _native_words(schema, values)
    except (TypeError, ValueError):
        return False
    if kind == 'RAW':
        return True
    if kind == 'PREFIX':
        quotient = words[0] // (1 << residual)
        return all((word // (1 << residual) == quotient for word in words))
    if kind == 'PAIR':
        return all((words[2 * group] == words[2 * group + 1] for group in range(n // 2)))
    address_width = (n - 1).bit_length()
    exempt = set(exceptions)
    return all((address in exempt or word == _predicted_word(words, address, address_width) for (address, word) in enumerate(words)))

def packed_memory(schema, values):
    ((kind, n, w, _, residual, exceptions), words) = _native_words(schema, values)
    if not supports_family(schema, values):
        raise ValueError('record violates its declared exact family')
    if kind == 'PREFIX':
        prefix_width = w - residual
        result = words[0] // (1 << residual)
        modulus = 1 << residual
        for (address, word) in enumerate(words):
            result += word % modulus << prefix_width + address * residual
        return result
    if kind == 'PAIR':
        retained_words = words[::2]
    elif kind == 'RAW':
        retained_words = words
    else:
        address_width = (n - 1).bit_length()
        if kind == 'GF2_PIVOT':
            retained_words = (words[0], *(words[1 << bit] for bit in range(address_width)))
        else:
            retained_words = (words[0], *(words[1 << bit] ^ words[0] for bit in range(address_width)))
        retained_words += tuple((words[address] ^ _predicted_word(words, address, address_width) for address in exceptions))
    return sum((word << index * w for (index, word) in enumerate(retained_words)))

def raw_memory(values, w):
    native_bounds(w, False)
    if not isinstance(values, (tuple, list)):
        raise ValueError('values must be a list or tuple')
    modulus = 1 << w
    result = 0
    for (index, value) in enumerate(values):
        _integer(value, 'sample')
        if not -(1 << w - 1) <= value < modulus:
            raise ValueError('sample has no native signed/unsigned representation')
        result += value % modulus << index * w
    return result

def _wires(wires):
    try:
        result = tuple(wires)
    except TypeError as failure:
        raise ValueError('wires must be an iterable of nonnegative indices') from failure
    if any((type(wire) is not int or wire < 0 for wire in result)) or len(set(result)) != len(result):
        raise ValueError('wire indices must be nonnegative distinct integers')
    return result

def read_word(state, wires):
    _integer(state, 'basis state')
    if state < 0:
        raise ValueError('basis state must be nonnegative')
    return sum(((state >> physical & 1) << logical for (logical, physical) in enumerate(_wires(wires))))

def write_word(state, wires, value):
    _integer(state, 'basis state')
    _integer(value, 'word value')
    wires = _wires(wires)
    if state < 0 or not 0 <= value < 1 << len(wires):
        raise ValueError('nonnegative state and fitting unsigned word required')
    for (logical, physical) in enumerate(wires):
        mask = 1 << physical
        state = state | mask if value >> logical & 1 else state & ~mask
    return state

def exact_knn(values, query, k):
    if not isinstance(values, (list, tuple)) or not isinstance(query, (list, tuple)):
        raise ValueError('record and query must be lists or tuples')
    if not query or len(query) > len(values):
        raise ValueError('query length must be between one and record length')
    for value in (*values, *query):
        _integer(value, 'sample')
    count = len(values) - len(query) + 1
    _integer(k, 'k')
    if not 1 <= k <= count:
        raise ValueError('k must be within the number of original stride-one windows')
    records = []
    for start in range(count):
        distance = 0
        for position in range(len(query)):
            difference = values[start + position] - query[position]
            distance += difference * difference
        records.append((distance, start))
    answer = [None] * k
    for candidate in records:
        rank = sum((other < candidate for other in records))
        if rank < k:
            answer[rank] = candidate
    return answer
