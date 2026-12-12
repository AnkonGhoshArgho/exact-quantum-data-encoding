from __future__ import annotations
from itertools import product
import unittest
from nativeqknn.controls import raw_coordinate_control, raw_reencode_control
from nativeqknn.ir import get, put
from nativeqknn.memory import MemorySpec
from nativeqknn.residual_query import build_residual_knn, score_bounds
from nativeqknn.verify import encoded_state, reference_knn, validate_program

def _reference_states(program, values, query):
    (spec, regs) = (program.spec, program.registers)
    initial = encoded_state(spec, values, regs['memory'])
    mask = (1 << spec.w) - 1
    for (word, q) in zip(regs['query'], query):
        initial = put(initial, word, q & mask)
    for (rank, (oi, od)) in enumerate(zip(regs['output_ids'], regs['output_distances'])):
        initial = put(initial, oi, 3 * rank + 1 & (1 << len(oi)) - 1)
        initial = put(initial, od, 7 * rank + 3 & (1 << len(od)) - 1)
    expected = initial
    neighbors = reference_knn(values, query, program.metadata['k'])
    for ((distance, identifier), oi, od) in zip(neighbors, regs['output_ids'], regs['output_distances']):
        expected = put(expected, oi, get(initial, oi) ^ identifier)
        expected = put(expected, od, get(initial, od) ^ distance)
    return (initial, expected)

class TestResidualQuery(unittest.TestCase):

    def _assert_query(self, program, values, query):
        (initial, expected) = _reference_states(program, values, query)
        self.assertEqual(program.circuit.run_basis(initial), expected, (program.spec.schema_json(), values, query))

    def test_exhaustive_tiny_prefix_memories_and_arbitrary_native_queries(self):
        cases = ((2, 0, 3, 2), (2, 1, 3, 3), (3, 0, 4, 2), (3, 1, 4, 3))
        for (width, residual_width, count, k) in cases:
            for signed in (False, True):
                spec = MemorySpec('PREFIX', count, width, signed, residual_bits=residual_width)
                program = build_residual_knn(spec, 1, k)
                low = -(1 << width - 1) if signed else 0
                high = (1 << width - 1) - 1 if signed else (1 << width) - 1
                for packed in range(1 << spec.storage_qubits):
                    bits = tuple((packed >> j & 1 for j in range(spec.storage_qubits)))
                    values = spec.decode_values(bits)
                    for query in range(low, high + 1):
                        self._assert_query(program, values, [query])

    def test_exhaustive_overlapping_two_coordinate_windows(self):
        for signed in (False, True):
            spec = MemorySpec('PREFIX', 3, 2, signed, residual_bits=1)
            program = build_residual_knn(spec, 2, 2)
            native = range(-2, 2) if signed else range(4)
            for packed in range(1 << spec.storage_qubits):
                values = spec.decode_values(tuple((packed >> j & 1 for j in range(spec.storage_qubits))))
                for query in product(native, repeat=2):
                    self._assert_query(program, values, query)

    def test_original_distances_ties_full_window_singleton_and_clean_lifecycle(self):
        cases = ((MemorySpec('PREFIX', 3, 3, True, residual_bits=1), [-4, -3, -4], 2, 2), (MemorySpec('PREFIX', 3, 3, True, residual_bits=0), [-1, -1, -1], 3, 1), (MemorySpec('PREFIX', 1, 2, True, residual_bits=1), [-2], 1, 1))
        for (spec, values, length, k) in cases:
            candidate = build_residual_knn(spec, length, k)
            validate_program(candidate, values, samples=3)
            for control in (raw_coordinate_control(candidate), raw_reencode_control(candidate)):
                validate_program(control, values, samples=3)
            if length == 2:
                self._assert_query(candidate, values, [-4, -4])

    def test_signed_full_residual_uses_exact_full_width_fallback(self):
        spec = MemorySpec('PREFIX', 3, 2, True, residual_bits=2)
        program = build_residual_knn(spec, 2, 2)
        self.assertFalse(program.metadata['residual_optimization_applied'])
        self.assertEqual(program.metadata['arithmetic_kernel'], 'full_width_fallback_signed_full_residual')
        values = [-2, 1, -1]
        for query in product(range(-2, 2), repeat=2):
            self._assert_query(program, values, query)
        validate_program(program, values, samples=3)

    def test_unsigned_full_residual_restores_when_score_exceeds_distance_width(self):
        spec = MemorySpec('PREFIX', 3, 2, False, residual_bits=2)
        for (length, k) in ((1, 3), (3, 1)):
            program = build_residual_knn(spec, length, k)
            self.assertTrue(program.metadata['residual_optimization_applied'])
            self.assertGreater(program.metadata['rank_score_width'], program.metadata['distance_width'])
            for values in ([0, 3, 1], [3, 3, 3]):
                for query in product(range(4), repeat=length):
                    self._assert_query(program, values, query)

    def test_narrow_rank_scores_restore_wider_original_distances(self):
        spec = MemorySpec('PREFIX', 3, 5, True, residual_bits=1)
        program = build_residual_knn(spec, 2, 2)
        self.assertLess(program.metadata['rank_score_width'], program.metadata['distance_width'])
        values = [-16, -15, -16]
        for query in ([-16, -16], [15, 15], [-16, 15], [0, 0]):
            self._assert_query(program, values, query)

    def test_coherent_database_query_outputs_and_matched_raw_controls(self):
        spec = MemorySpec('PREFIX', 3, 3, True, residual_bits=1)
        candidate = build_residual_knn(spec, 2, 2)
        cases = (([-4, -3, -4], [-4, -4]), ([2, 3, 3], [-4, 3]), ([-2, -1, -1], [3, 3]), ([0, 1, 0], [-1, 2]))
        for program in (candidate, raw_coordinate_control(candidate), raw_reencode_control(candidate)):
            (source, expected) = ({}, {})
            for (index, (values, query)) in enumerate(cases):
                (initial, result) = _reference_states(program, values, query)
                amplitude = 1j ** index / 2
                (source[initial], expected[result]) = (amplitude, amplitude)
            self.assertEqual(program.circuit.run_sparse(source), expected)

    def test_public_score_bounds_and_schema_validation(self):
        bounds = score_bounds(3, 1, 2)
        self.assertEqual(bounds['offset'], 26)
        self.assertEqual(bounds['score_maximum'], 52)
        self.assertEqual(bounds['score_width'], 6)
        zero = score_bounds(3, 0, 2)
        self.assertEqual((zero['offset'], zero['score_maximum'], zero['score_width']), (0, 0, 1))
        for args in ((0, 0, 1), (3, 4, 1), (3, 1, 0)):
            with self.assertRaises(ValueError):
                score_bounds(*args)
        with self.assertRaises(ValueError):
            build_residual_knn(MemorySpec('RAW', 3, 2, False), 1, 1)
if __name__ == '__main__':
    unittest.main()
