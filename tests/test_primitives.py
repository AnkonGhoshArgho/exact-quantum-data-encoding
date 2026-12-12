from __future__ import annotations
import math
import unittest
from nativeqknn.arithmetic import add_into, distance_width, distance_xor, multiply_add, squared_difference_add, subtract_into, unsigned_lt_xor
from nativeqknn.ir import Circuit, get, put
from nativeqknn.memory import MemorySpec
from nativeqknn.selection import id_width, topk_xor
from nativeqknn.system import build_point

def _signed(value, width):
    return value - (1 << width) if value >> width - 1 & 1 else value

class TestArithmetic(unittest.TestCase):

    def test_exhaustive_add_and_subtract(self):
        for width in range(1, 4):
            for (operation, sign) in ((add_into, 1), (subtract_into, -1)):
                c = Circuit()
                (a, b) = (c.alloc(width, 'a'), c.alloc(width, 'b'))
                operation(c, a, b)
                mask = (1 << width) - 1
                for av in range(1 << width):
                    for bv in range(1 << width):
                        initial = put(put(0, a, av), b, bv)
                        expected = put(initial, b, bv + sign * av & mask)
                        self.assertEqual(c.run_basis(initial), expected, (operation.__name__, width, av, bv))

    def test_exhaustive_comparison_arbitrary_target(self):
        for width in range(1, 4):
            c = Circuit()
            (a, b, out) = (c.alloc(width), c.alloc(width), c.alloc(1))
            unsigned_lt_xor(c, a, b, out[0])
            for av in range(1 << width):
                for bv in range(1 << width):
                    for y in (0, 1):
                        initial = put(put(put(0, a, av), b, bv), out, y)
                        expected = put(initial, out, y ^ (av < bv))
                        self.assertEqual(c.run_basis(initial), expected, (width, av, bv, y))

    def test_schoolbook_multiply_add_and_square(self):
        for width in range(1, 4):
            for square in (False, True):
                c = Circuit()
                a = c.alloc(width)
                b = a if square else c.alloc(width)
                acc = c.alloc(2 * width)
                multiply_add(c, a, b, acc)
                mask = (1 << 2 * width) - 1
                for av in range(1 << width):
                    for bv in (av,) if square else range(1 << width):
                        for y in (0, mask):
                            initial = put(put(put(0, a, av), b, bv), acc, y)
                            expected = put(initial, acc, y + av * bv & mask)
                            self.assertEqual(c.run_basis(initial), expected, (width, square, av, bv, y))

    def test_exhaustive_signed_unsigned_squared_difference(self):
        for width in range(1, 4):
            bits = distance_width(width, 1)
            mask = (1 << bits) - 1
            for signed in (False, True):
                for xor_output in (False, True):
                    c = Circuit()
                    (a, b, out) = (c.alloc(width), c.alloc(width), c.alloc(bits))
                    if xor_output:
                        distance_xor(c, a, b, out, signed=signed)
                    else:
                        squared_difference_add(c, a, b, out, signed=signed)
                    for av in range(1 << width):
                        for bv in range(1 << width):
                            left = _signed(av, width) if signed else av
                            right = _signed(bv, width) if signed else bv
                            distance = (left - right) ** 2
                            self.assertLessEqual(distance, mask)
                            for y in (0, mask):
                                initial = put(put(put(0, a, av), b, bv), out, y)
                                value = y ^ distance if xor_output else y + distance & mask
                                expected = put(initial, out, value)
                                self.assertEqual(c.run_basis(initial), expected, (width, signed, xor_output, av, bv, y))

    def test_distance_accumulation_and_bound(self):
        for signed in (False, True):
            c = Circuit()
            (width, length) = (3, 3)
            a = [c.alloc(width) for _ in range(length)]
            b = [c.alloc(width) for _ in range(length)]
            out = c.alloc(distance_width(width, length))
            for (left, right) in zip(a, b):
                squared_difference_add(c, left, right, out, signed=signed)
            pairs = (([0, 7, 1], [7, 0, 6]), ([4, 4, 4], [3, 3, 3]))
            for (left_values, right_values) in pairs:
                initial = 0
                for (word, value) in zip(a + b, left_values + right_values):
                    initial = put(initial, word, value)
                convert = (lambda x: _signed(x, width)) if signed else int
                distance = sum(((convert(x) - convert(y)) ** 2 for (x, y) in zip(left_values, right_values)))
                expected = put(initial, out, distance)
                self.assertEqual(c.run_basis(initial), expected)
        self.assertEqual(distance_width(3, 3), (3 * 7 ** 2).bit_length())

class TestSelection(unittest.TestCase):

    @staticmethod
    def _program(count, k, width=4):
        c = Circuit()
        distances = [c.alloc(width) for _ in range(count)]
        out_ids = [c.alloc(id_width(count)) for _ in range(k)]
        out_distances = [c.alloc(width) for _ in range(k)]
        topk_xor(c, distances, out_ids, out_distances)
        return (c, distances, out_ids, out_distances)

    def test_topk_non_power_of_two_ties_maximum_and_arbitrary_outputs(self):
        for count in (1, 3, 4, 5):
            for k in sorted({1, count}):
                (c, distances, out_ids, out_distances) = self._program(count, k)
                patterns = ([15] * count, list(reversed(range(count))), [7 * i + 15 & 15 for i in range(count)], [0 if i % 2 else 15 for i in range(count)])
                for values in patterns:
                    for arbitrary in (False, True):
                        initial = 0
                        for (word, value) in zip(distances, values):
                            initial = put(initial, word, value)
                        initial_ids = []
                        initial_distances = []
                        for rank in range(k):
                            iy = (1 << len(out_ids[rank])) - 1 ^ rank if arbitrary else 0
                            dy = 15 - rank if arbitrary else 0
                            initial_ids.append(iy)
                            initial_distances.append(dy)
                            initial = put(put(initial, out_ids[rank], iy), out_distances[rank], dy)
                        expected = initial
                        ordered = sorted(range(count), key=lambda i: (values[i], i))[:k]
                        for (rank, index) in enumerate(ordered):
                            expected = put(expected, out_ids[rank], initial_ids[rank] ^ index)
                            expected = put(expected, out_distances[rank], initial_distances[rank] ^ values[index])
                        self.assertEqual(c.run_basis(initial), expected, (count, k, values, arbitrary))

    def test_sparse_complex_phase_preservation(self):
        (c, distances, out_ids, out_distances) = self._program(3, 2, width=2)
        (amplitudes, expected) = ({}, {})
        cases = (([3, 1, 1], 0, 1 / math.sqrt(3)), ([0, 3, 2], 1, 1j / math.sqrt(3)), ([2, 2, 2], 2, -1 / math.sqrt(3)))
        for (values, y, amplitude) in cases:
            initial = 0
            for (word, value) in zip(distances, values):
                initial = put(initial, word, value)
            for rank in range(2):
                initial = put(put(initial, out_ids[rank], y), out_distances[rank], 3 - y)
            result = initial
            ordered = sorted(range(3), key=lambda i: (values[i], i))[:2]
            for (rank, index) in enumerate(ordered):
                result = put(put(result, out_ids[rank], y ^ index), out_distances[rank], 3 - y ^ values[index])
            (amplitudes[initial], expected[result]) = (amplitude, amplitude)
        self.assertEqual(c.run_sparse(amplitudes), expected)

class TestCompiledQuantumPrimitives(unittest.TestCase):

    def test_toffoli_clifford_t_operator_has_exact_permutation_and_phase(self):
        import numpy as np
        from qiskit.quantum_info import Operator
        c = Circuit()
        q = c.alloc(3)
        c.ccx(*q)
        actual = np.asarray(Operator(c.qiskit(decompose=True)).data)
        expected = np.zeros((8, 8), dtype=complex)
        for initial in range(8):
            expected[initial ^ (4 if initial & 3 == 3 else 0), initial] = 1
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_compiled_point_superposed_memory_address_and_arbitrary_output(self):
        import numpy as np
        from qiskit.quantum_info import Statevector
        spec = MemorySpec(kind='GF2_ADDRESS_AFFINE', n=4, w=1, signed=False)
        program = build_point(spec)
        (c, registers) = (program.circuit, program.registers)
        (memory, address, output) = (registers['memory'], registers['address'], registers['output'])
        (source, expected) = ({}, {})
        normalization = math.sqrt((1 << len(memory)) * 4 * 2)
        for packed in range(1 << len(memory)):
            bits = tuple((packed >> j & 1 for j in range(len(memory))))
            values = spec.decode_values(bits)
            for index in range(4):
                for y in (0, 1):
                    initial = put(put(put(0, memory, packed), address, index), output, y)
                    amplitude = 1j ** ((packed + index + 2 * y) % 4) / normalization
                    result = put(initial, output, y ^ values[index])
                    (source[initial], expected[result]) = (amplitude, amplitude)
        self.assertEqual(c.run_sparse(source), expected)
        vector = np.zeros(1 << c.n_qubits, dtype=complex)
        reference = np.zeros_like(vector)
        for (state, amplitude) in source.items():
            vector[state] = amplitude
        for (state, amplitude) in expected.items():
            reference[state] = amplitude
        actual = Statevector(vector).evolve(c.qiskit(decompose=True)).data
        np.testing.assert_allclose(actual, reference, atol=1e-12, rtol=0)
if __name__ == '__main__':
    unittest.main()
