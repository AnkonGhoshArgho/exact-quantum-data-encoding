from __future__ import annotations

def _word(wires, name):
    wires = tuple(wires)
    if not wires or len(set(wires)) != len(wires):
        raise ValueError(f'{name} must be a nonempty word of distinct wires')
    return wires

def _disjoint(*words):
    flat = [q for word in words for q in word]
    if len(set(flat)) != len(flat):
        raise ValueError('arithmetic targets and inputs overlap')

def _maj(a, b, carry):
    return [('cx', a, b), ('cx', a, carry), ('ccx', carry, b, a)]

def _uma(a, b, carry):
    return [('ccx', carry, b, a), ('cx', a, carry), ('cx', carry, b)]

def _add_schedule(a, b, carry):
    schedule = []
    for j in range(len(a)):
        schedule.extend(_maj(a[j], b[j], carry if j == 0 else a[j - 1]))
    for j in reversed(range(len(a))):
        schedule.extend(_uma(a[j], b[j], carry if j == 0 else a[j - 1]))
    return schedule

def add_into(c, a, b):
    (a, b) = (_word(a, 'a'), _word(b, 'b'))
    if len(a) != len(b):
        raise ValueError('adder widths differ')
    _disjoint(a, b)
    carry = c.alloc(1, 'adder carry')
    c.extend(_add_schedule(a, b, carry[0]))
    c.free(carry)

def subtract_into(c, a, b):
    (a, b) = (_word(a, 'a'), _word(b, 'b'))
    if len(a) != len(b):
        raise ValueError('subtractor widths differ')
    _disjoint(a, b)
    carry = c.alloc(1, 'subtractor carry')
    c.extend(reversed(_add_schedule(a, b, carry[0])))
    c.free(carry)

def unsigned_lt_xor(c, a, b, target):
    (a, b) = (_word(a, 'a'), _word(b, 'b'))
    if len(a) != len(b):
        raise ValueError('comparator widths differ')
    _disjoint(a, b, (target,))
    carry = c.alloc(1, 'comparison carry')
    for q in a:
        c.x(q)
    cascade = []
    for j in range(len(a)):
        cascade.extend(_maj(a[j], b[j], carry[0] if j == 0 else a[j - 1]))
    c.extend(cascade)
    c.cx(a[-1], target)
    c.extend(reversed(cascade))
    for q in reversed(a):
        c.x(q)
    c.free(carry)

def multiply_add(c, left, right, acc):
    (left, right, acc) = (_word(left, 'left'), _word(right, 'right'), _word(acc, 'accumulator'))
    if set(acc) & (set(left) | set(right)):
        raise ValueError('multiplication accumulator overlaps an input')
    row = c.alloc(len(acc), 'multiplication partial row')
    for (i, control) in enumerate(left):
        products = []
        for (j, other) in enumerate(right):
            if i + j >= len(acc):
                continue
            products.append(('cx', control, row[i + j]) if control == other else ('ccx', control, other, row[i + j]))
        if not products:
            continue
        c.extend(products)
        add_into(c, row, acc)
        c.extend(reversed(products))
    c.free(row)

def _conditional_negate(c, control, word):
    for q in word:
        c.cx(control, q)
    for j in reversed(range(len(word))):
        c.mcx((control, *word[:j]), word[j])

def squared_difference_add(c, left, right, acc, signed=False):
    (left, right, acc) = (_word(left, 'left'), _word(right, 'right'), _word(acc, 'accumulator'))
    if len(left) != len(right):
        raise ValueError('native distance widths differ')
    if len(acc) < (((1 << len(left)) - 1) ** 2).bit_length():
        raise ValueError('distance accumulator cannot hold a maximum square')
    if set(acc) & (set(left) | set(right)):
        raise ValueError('distance accumulator overlaps an input')
    w = len(left)
    difference = c.alloc(w + 1, 'widened signed difference')
    rhs = c.alloc(w + 1, 'widened subtraction operand')
    sign = c.alloc(1, 'difference sign')
    start = len(c.gates)
    for (source, target) in zip(left, difference):
        c.cx(source, target)
    for (source, target) in zip(right, rhs):
        c.cx(source, target)
    if signed:
        c.cx(left[-1], difference[-1])
        c.cx(right[-1], rhs[-1])
    subtract_into(c, rhs, difference)
    c.cx(difference[-1], sign[0])
    _conditional_negate(c, sign[0], difference)
    preparation = list(c.gates[start:])
    multiply_add(c, difference[:w], difference[:w], acc)
    c.extend(reversed(preparation))
    c.free(sign)
    c.free(rhs)
    c.free(difference)

def distance_xor(c, left, right, out, signed=False):
    out = _word(out, 'distance output')
    if set(out) & (set(left) | set(right)):
        raise ValueError('distance XOR output overlaps an input')
    accumulator = c.alloc(len(out), 'squared-distance XOR accumulator')
    start = len(c.gates)
    squared_difference_add(c, left, right, accumulator, signed=signed)
    computation = list(c.gates[start:])
    for (a, b) in zip(accumulator, out):
        c.cx(a, b)
    c.extend(reversed(computation))
    c.free(accumulator)

def distance_width(native_width, window_length):
    if native_width < 1 or window_length < 1:
        raise ValueError('positive native width and window length are required')
    return (window_length * ((1 << native_width) - 1) ** 2).bit_length()
