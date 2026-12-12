from __future__ import annotations
from collections import defaultdict
from contextlib import contextmanager
import operator
from .arithmetic import add_into, subtract_into
MODES = ('symmetric_rows', 'controlled_increments')

def _increment_cost(control_count, width):
    return sum((1 if control_count + bit <= 2 else 2 * (control_count + bit) - 3 for bit in range(width)))

def _increment(circuit, controls, word, subtract=False):
    (controls, word) = (tuple(controls), tuple(word))
    positions = range(len(word)) if subtract else reversed(range(len(word)))
    for bit in positions:
        circuit.mcx((*controls, *word[:bit]), word[bit])

def square_add(circuit, value, accumulator, *, signed=False, shift=0, subtract=False, mode='symmetric_rows'):
    (value, accumulator) = (tuple(value), tuple(accumulator))
    if mode not in MODES:
        raise ValueError('unknown exact squaring pilot mode')
    if len(set(value)) != len(value) or not accumulator or len(set(accumulator)) != len(accumulator):
        raise ValueError('distinct input/accumulator wires are required')
    if set(value) & set(accumulator):
        raise ValueError('square input overlaps accumulator')
    try:
        shift = operator.index(shift)
    except TypeError as error:
        raise ValueError('integer shift required') from error
    if shift < 0:
        raise ValueError('negative shift')
    terms = []
    for (bit, wire) in enumerate(value):
        position = 2 * bit + shift
        if position < len(accumulator):
            terms.append((position, (wire,), False))
        for other_bit in range(bit + 1, len(value)):
            position = bit + other_bit + 1 + shift
            if position < len(accumulator):
                negative = bool(signed and other_bit == len(value) - 1)
                terms.append((position, (wire, value[other_bit]), negative))
    if mode == 'controlled_increments':
        for (position, controls, negative) in terms:
            _increment(circuit, controls, accumulator[position:], bool(subtract) ^ negative)
        return
    for negative in (False, True):
        columns = defaultdict(list)
        for (position, controls, sign) in terms:
            if sign == negative:
                columns[position].append(controls)
        for row_index in range(max(map(len, columns.values()), default=0)):
            row_terms = [(position, controls[row_index]) for (position, controls) in sorted(columns.items()) if row_index < len(controls)]
            offset = row_terms[0][0]
            target = accumulator[offset:]
            is_subtract = bool(subtract) ^ negative
            if len(row_terms) == 1 and _increment_cost(len(row_terms[0][1]), len(target)) <= 6 * len(target) + 2:
                _increment(circuit, row_terms[0][1], target, is_subtract)
                continue
            row = circuit.alloc(len(target), 'pilot symmetric square row')
            preparation = [('cx', controls[0], row[position - offset]) if len(controls) == 1 else ('ccx', *controls, row[position - offset]) for (position, controls) in row_terms]
            circuit.extend(preparation)
            (subtract_into if is_subtract else add_into)(circuit, row, target)
            circuit.extend(reversed(preparation))
            circuit.free(row)

def squared_difference_add_signed(circuit, left, right, accumulator, *, signed=False, mode='symmetric_rows'):
    (left, right, accumulator) = (tuple(left), tuple(right), tuple(accumulator))
    if not left or len(left) != len(right) or len(set(left)) != len(left) or (len(set(right)) != len(right)):
        raise ValueError('equal nonempty native input widths are required')
    if not accumulator or len(set(accumulator)) != len(accumulator):
        raise ValueError('distinct accumulator wires are required')
    if set(accumulator) & (set(left) | set(right)):
        raise ValueError('distance accumulator overlaps input')
    if len(accumulator) < (((1 << len(left)) - 1) ** 2).bit_length():
        raise ValueError('distance accumulator cannot hold maximum square')
    difference = circuit.alloc(len(left) + 1, 'pilot signed difference')
    rhs = circuit.alloc(len(left) + 1, 'pilot subtraction operand')
    start = len(circuit.gates)
    for (source, target) in zip(left, difference):
        circuit.cx(source, target)
    for (source, target) in zip(right, rhs):
        circuit.cx(source, target)
    if signed:
        circuit.cx(left[-1], difference[-1])
        circuit.cx(right[-1], rhs[-1])
    subtract_into(circuit, rhs, difference)
    preparation = list(circuit.gates[start:])
    square_add(circuit, difference, accumulator, signed=True, mode=mode)
    circuit.extend(reversed(preparation))
    circuit.free(rhs)
    circuit.free(difference)

@contextmanager
def arithmetic_optimization(mode='symmetric_rows', *, avoid_absolute_value=False):
    if mode not in MODES:
        raise ValueError('unknown exact squaring pilot mode')
    from . import arithmetic, pair_query, residual_arithmetic, residual_query, system
    original_unsigned = arithmetic.multiply_add
    original_mixed = residual_arithmetic.multiply_add

    def unsigned(circuit, left, right, accumulator):
        (left, right) = (tuple(left), tuple(right))
        if left == right:
            return square_add(circuit, left, accumulator, mode=mode)
        return original_unsigned(circuit, left, right, accumulator)

    def mixed(circuit, left, right, accumulator, left_signed=False, right_signed=False, shift=0, subtract=False):
        (left, right) = (tuple(left), tuple(right))
        if left == right and bool(left_signed) == bool(right_signed):
            return square_add(circuit, left, accumulator, signed=left_signed, shift=shift, subtract=subtract, mode=mode)
        return original_mixed(circuit, left, right, accumulator, left_signed=left_signed, right_signed=right_signed, shift=shift, subtract=subtract)

    def signed_difference(circuit, left, right, accumulator, signed=False):
        return squared_difference_add_signed(circuit, left, right, accumulator, signed=signed, mode=mode)
    replacements = ((arithmetic, 'multiply_add', unsigned), (residual_arithmetic, 'unsigned_multiply_add', unsigned), (residual_arithmetic, 'multiply_add', mixed), (residual_query, 'multiply_add', mixed), (pair_query, 'multiply_add', mixed))
    if avoid_absolute_value:
        replacements += ((arithmetic, 'squared_difference_add', signed_difference), (system, 'squared_difference_add', signed_difference))
    previous = [(module, name, getattr(module, name)) for (module, name, _) in replacements]
    try:
        for (module, name, function) in replacements:
            setattr(module, name, function)
        yield
    finally:
        for (module, name, function) in reversed(previous):
            setattr(module, name, function)
