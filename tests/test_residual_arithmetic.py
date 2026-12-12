from __future__ import annotations
import unittest
from itertools import product
from nativeqknn.ir import Circuit, put
from nativeqknn.residual_arithmetic import add_constant_into, multiply_add, residual_term_add, residual_term_add_expanded, signed_add_into, signed_multiply_add, square_add

def _value(pattern, width, signed):
    return pattern - (1 << width) if signed and pattern >> width - 1 & 1 else pattern

class TestResidualArithmetic(unittest.TestCase):

    def test_tight_prefix_score_bound_exhaustive_original_native_domain(self):
        for width in range(1, 4):
            maximum_difference = (1 << width) - 1
            for signed in (False, True):
                low = -(1 << width - 1) if signed else 0
                high = (1 << width - 1) - 1 if signed else maximum_difference
                for residual_width in range(width + (0 if signed else 1)):
                    residual_maximum = (1 << residual_width) - 1
                    bound = 2 * maximum_difference * residual_maximum - residual_maximum ** 2
                    (scalar_minimum, scalar_maximum) = (None, None)
                    for base in range(low, high - residual_maximum + 1, 1 << residual_width):
                        for residual in range(residual_maximum + 1):
                            sample = base + residual
                            self.assertLessEqual(low, sample)
                            self.assertLessEqual(sample, high)
                            for query in range(low, high + 1):
                                score = residual ** 2 + 2 * (base - query) * residual
                                self.assertEqual(score + (base - query) ** 2, (sample - query) ** 2)
                                self.assertGreaterEqual(score, -bound)
                                self.assertLessEqual(score, bound)
                                scalar_minimum = score if scalar_minimum is None else min(scalar_minimum, score)
                                scalar_maximum = score if scalar_maximum is None else max(scalar_maximum, score)
                        (length, modulus) = (2, 1 << max(1, (2 * maximum_difference ** 2).bit_length()))
                        offset = length * bound
                        for residuals in product(range(residual_maximum + 1), repeat=length):
                            for query in product(range(low, high + 1), repeat=length):
                                reduced = sum((z * (z + 2 * (base - q)) for (z, q) in zip(residuals, query)))
                                shifted = offset + reduced
                                common = sum(((base - q) ** 2 for q in query))
                                exact = sum(((base + z - q) ** 2 for (z, q) in zip(residuals, query)))
                                self.assertGreaterEqual(shifted, 0)
                                self.assertLessEqual(shifted, 2 * offset)
                                self.assertEqual((shifted - offset + common) % modulus, exact)
                    self.assertEqual(scalar_minimum, -bound)
                    self.assertEqual(scalar_maximum, bound)

    def test_exhaustive_mixed_width_signed_products(self):
        for left_width in range(1, 4):
            for right_width in range(1, 4):
                for accumulator_width in sorted({2, left_width + right_width}):
                    mask = (1 << accumulator_width) - 1
                    for left_signed in (False, True):
                        for right_signed in (False, True):
                            for shift in (0, 1):
                                for subtract in (False, True):
                                    c = Circuit()
                                    (left, right) = (c.alloc(left_width), c.alloc(right_width))
                                    acc = c.alloc(accumulator_width)
                                    multiply_add(c, left, right, acc, left_signed=left_signed, right_signed=right_signed, shift=shift, subtract=subtract)
                                    sign = -1 if subtract else 1
                                    for x in range(1 << left_width):
                                        for y in range(1 << right_width):
                                            product = sign * _value(x, left_width, left_signed) * _value(y, right_width, right_signed) * (1 << shift)
                                            for initial_acc in (0, mask):
                                                initial = put(put(put(0, left, x), right, y), acc, initial_acc)
                                                expected = put(initial, acc, initial_acc + product & mask)
                                                self.assertEqual(c.run_basis(initial), expected, (left_width, right_width, accumulator_width, left_signed, right_signed, shift, subtract, x, y, initial_acc))

    def test_signed_square_wrapper_and_unsigned_square(self):
        for width in range(1, 4):
            for signed in (False, True):
                c = Circuit()
                (value, acc) = (c.alloc(width), c.alloc(2 * width + 1))
                if signed:
                    signed_multiply_add(c, value, value, acc)
                else:
                    square_add(c, value, acc)
                mask = (1 << len(acc)) - 1
                for pattern in range(1 << width):
                    integer = _value(pattern, width, signed)
                    initial = put(put(0, value, pattern), acc, mask)
                    expected = put(initial, acc, mask + integer * integer & mask)
                    self.assertEqual(c.run_basis(initial), expected)

    def test_mixed_add_shift_subtract_and_public_constants(self):
        for source_width in range(1, 4):
            for acc_width in (2, 5):
                mask = (1 << acc_width) - 1
                for signed in (False, True):
                    for subtract in (False, True):
                        for shift in (0, 1, 5):
                            c = Circuit()
                            (source, acc) = (c.alloc(source_width), c.alloc(acc_width))
                            signed_add_into(c, source, acc, signed=signed, subtract=subtract, shift=shift)
                            for pattern in range(1 << source_width):
                                term = _value(pattern, source_width, signed) << shift
                                if subtract:
                                    term = -term
                                for initial_acc in range(1 << acc_width):
                                    initial = put(put(0, source, pattern), acc, initial_acc)
                                    expected = put(initial, acc, initial_acc + term & mask)
                                    self.assertEqual(c.run_basis(initial), expected)
        for acc_width in range(1, 5):
            mask = (1 << acc_width) - 1
            for constant in (-33, -3, -1, 0, 1, 7, 32):
                c = Circuit()
                acc = c.alloc(acc_width)
                add_constant_into(c, constant, acc)
                for initial_acc in range(1 << acc_width):
                    initial = put(0, acc, initial_acc)
                    self.assertEqual(c.run_basis(initial), put(initial, acc, initial_acc + constant & mask))

    def test_factored_residual_kernel_matches_expanded_identity(self):
        for residual_width in (1, 2, 3):
            diff_width = 4
            bits = 9
            mask = (1 << bits) - 1
            programs = []
            for kernel in (residual_term_add, residual_term_add_expanded):
                c = Circuit()
                (residual, difference, acc) = (c.alloc(residual_width), c.alloc(diff_width), c.alloc(bits))
                kernel(c, residual, difference, acc)
                programs.append((c, residual, difference, acc))
            for z in range(1 << residual_width):
                for pattern in range(1 << diff_width):
                    t = _value(pattern, diff_width, True)
                    for y in (0, mask):
                        for (c, residual, difference, acc) in programs:
                            initial = put(put(put(0, residual, z), difference, pattern), acc, y)
                            expected = put(initial, acc, y + z * (z + 2 * t) & mask)
                            self.assertEqual(c.run_basis(initial), expected, (residual_width, z, t, y))

    def test_empty_residual_and_overshift_emit_identity(self):
        c = Circuit()
        (value, acc) = (c.alloc(3), c.alloc(4))
        square_add(c, (), acc)
        residual_term_add(c, (), value, acc)
        multiply_add(c, (), value, acc, right_signed=True)
        multiply_add(c, value, value, acc, shift=4)
        signed_add_into(c, (), acc)
        self.assertEqual(c.gates, [])
        self.assertEqual(c.n_qubits, 7)

    def test_kernel_preserves_complex_coherent_inputs_and_arbitrary_target(self):
        c = Circuit()
        (residual, difference, acc) = (c.alloc(2), c.alloc(4), c.alloc(8))
        residual_term_add(c, residual, difference, acc)
        (source, expected) = ({}, {})
        for (z, t, y, amplitude) in ((0, -7, 17, 1), (3, 4, 253, 1j), (2, -3, 129, -1), (1, 7, 31, -1j)):
            initial = put(put(put(0, residual, z), difference, t & 15), acc, y)
            result = put(initial, acc, y + z * (z + 2 * t) & 255)
            (source[initial], expected[result]) = (amplitude, amplitude)
        self.assertEqual(c.run_sparse(source), expected)
if __name__ == '__main__':
    unittest.main()
