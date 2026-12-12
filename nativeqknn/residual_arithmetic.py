from __future__ import annotations
import operator
from .arithmetic import add_into, multiply_add as unsigned_multiply_add, subtract_into

def _word(wires, label, allow_empty=False):
    result = tuple(wires)
    if not result and (not allow_empty) or len(set(result)) != len(result):
        raise ValueError(f'{label} must contain distinct wires and have valid width')
    return result

def _shift(value):
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError('integer bit shift required') from error
    if result < 0:
        raise ValueError('negative bit shift')
    return result

def _check_accumulator(acc, *inputs):
    acc = _word(acc, 'accumulator')
    if any((set(acc) & set(word) for word in inputs)):
        raise ValueError('accumulator overlaps an input')
    return acc

def _extended_copy_schedule(source, target, signed, shift=0):
    if not source:
        return []
    gates = []
    for bit in range(shift, len(target)):
        offset = bit - shift
        if offset < len(source):
            control = source[offset]
        elif signed:
            control = source[-1]
        else:
            continue
        gates.append(('cx', control, target[bit]))
    return gates

def signed_add_into(c, value, acc, signed=True, subtract=False, shift=0):
    value = _word(value, 'source', allow_empty=True)
    acc = _check_accumulator(acc, value)
    shift = _shift(shift)
    if not value or shift >= len(acc):
        return
    row = c.alloc(len(acc), 'mixed-width addend')
    preparation = _extended_copy_schedule(value, row, signed, shift)
    c.extend(preparation)
    (subtract_into if subtract else add_into)(c, row, acc)
    c.extend(reversed(preparation))
    c.free(row)

def add_constant_into(c, value, acc):
    acc = _word(acc, 'accumulator')
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError('constant must be an integer') from error
    value %= 1 << len(acc)
    if not value:
        return
    row = c.alloc(len(acc), 'public constant addend')
    gates = [('x', row[bit]) for bit in range(len(acc)) if value >> bit & 1]
    c.extend(gates)
    add_into(c, row, acc)
    c.extend(reversed(gates))
    c.free(row)

def multiply_add(c, left, right, acc, left_signed=False, right_signed=False, shift=0, subtract=False):
    left = _word(left, 'left operand', allow_empty=True)
    right = _word(right, 'right operand', allow_empty=True)
    acc = _check_accumulator(acc, left, right)
    shift = _shift(shift)
    if not left or not right or shift >= len(acc):
        return
    if len(left) > len(right):
        (left, right) = (right, left)
        (left_signed, right_signed) = (right_signed, left_signed)
    row = c.alloc(len(acc), 'mixed-width product row')
    for (bit, control) in enumerate(left):
        offset = bit + shift
        if offset >= len(acc):
            continue
        preparation = []
        for target_bit in range(offset, len(acc)):
            right_bit = target_bit - offset
            if right_bit < len(right):
                other = right[right_bit]
            elif right_signed:
                other = right[-1]
            else:
                continue
            preparation.append(('cx', control, row[target_bit]) if control == other else ('ccx', control, other, row[target_bit]))
        if not preparation:
            continue
        c.extend(preparation)
        negative_weight = bool(left_signed and bit == len(left) - 1)
        operation = subtract_into if bool(subtract) ^ negative_weight else add_into
        operation(c, row, acc)
        c.extend(reversed(preparation))
    c.free(row)

def signed_multiply_add(c, left, right, acc, shift=0, subtract=False):
    multiply_add(c, left, right, acc, left_signed=True, right_signed=True, shift=shift, subtract=subtract)

def square_add(c, value, acc, subtract=False):
    value = _word(value, 'unsigned square operand', allow_empty=True)
    acc = _check_accumulator(acc, value)
    if not value:
        return
    if subtract:
        multiply_add(c, value, value, acc, subtract=True)
    else:
        unsigned_multiply_add(c, value, value, acc)

def residual_term_add_expanded(c, residual, base_minus_query, acc):
    residual = _word(residual, 'unsigned residual', allow_empty=True)
    base_minus_query = _word(base_minus_query, 'signed base-minus-query')
    acc = _check_accumulator(acc, residual, base_minus_query)
    if not residual:
        return
    square_add(c, residual, acc)
    multiply_add(c, residual, base_minus_query, acc, right_signed=True, shift=1)

def residual_term_add(c, residual, base_minus_query, acc):
    residual = _word(residual, 'unsigned residual', allow_empty=True)
    base_minus_query = _word(base_minus_query, 'signed base-minus-query')
    acc = _check_accumulator(acc, residual, base_minus_query)
    if not residual:
        return
    factor = c.alloc(max(len(base_minus_query), len(residual)) + 2, 'signed residual factor')
    start = len(c.gates)
    c.extend(_extended_copy_schedule(base_minus_query, factor, signed=True, shift=1))
    signed_add_into(c, residual, factor, signed=False)
    preparation = tuple(c.gates[start:])
    multiply_add(c, residual, factor, acc, right_signed=True)
    c.extend(reversed(preparation))
    c.free(factor)
