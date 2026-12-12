from itertools import product
import unittest
from nativeqknn.ir import get, put
from nativeqknn.memory import MemorySpec
from nativeqknn.pair_query import build_polynomial_knn
from nativeqknn.system import build_knn, build_lifecycle

def encoded_integer(spec, values):
    return sum((bit << offset for (offset, bit) in enumerate(spec.encode_values(values))))

def original_integer(values, width):
    return sum(((value & (1 << width) - 1) << index * width for (index, value) in enumerate(values)))

def case_states(program, values, query, fill=0):
    (registers, spec) = (program.registers, program.spec)
    mask = (1 << spec.w) - 1
    initial = put(0, registers['memory'], encoded_integer(spec, values))
    for (word, value) in zip(registers['query'], query):
        initial = put(initial, word, value & mask)
    for word in (*registers['output_ids'], *registers['output_distances']):
        initial = put(initial, word, fill & (1 << len(word)) - 1)
    ranked = sorted(((sum(((values[i + j] - query[j]) ** 2 for j in range(len(query)))), i) for i in range(len(values) - len(query) + 1)))[:program.metadata['k']]
    expected = initial
    for ((distance, identifier), id_word, distance_word) in zip(ranked, registers['output_ids'], registers['output_distances']):
        expected = put(expected, id_word, get(initial, id_word) ^ identifier)
        expected = put(expected, distance_word, get(initial, distance_word) ^ distance)
    return (initial, expected)

class PairQueryTests(unittest.TestCase):

    def assert_contract(self, program, values, query, fill=0):
        (initial, expected) = case_states(program, values, query, fill)
        self.assertEqual(program.circuit.run_basis(initial), expected)

    def test_unfolded_and_grouped_unsigned_original_metric(self):
        for k in (1, 2):
            raw = MemorySpec('RAW', 4, 2, signed=False)
            pair = MemorySpec('PAIR', 4, 2, signed=False)
            programs = (build_polynomial_knn(raw, 2, k), build_polynomial_knn(pair, 2, k), build_polynomial_knn(pair, 2, k, grouped_pairs=True), build_polynomial_knn(raw, 2, k, grouped_pairs=True))
            for values in ((0, 0, 3, 3), (3, 3, 0, 0), (1, 1, 1, 1)):
                for (index, query) in enumerate(product(range(4), repeat=2)):
                    for program in programs:
                        self.assert_contract(program, values, query, fill=index)

    def test_unique_odd_start_optimum_is_not_discarded(self):
        (values, query) = ((0, 0, 3, 3), (0, 3))
        for kind in ('RAW', 'PAIR'):
            program = build_polynomial_knn(MemorySpec(kind, 4, 2, signed=False), 2, 2, grouped_pairs=True)
            (initial, expected) = case_states(program, values, query)
            result = program.circuit.run_basis(initial)
            self.assertEqual(result, expected)
            self.assertEqual(get(result, program.registers['output_ids'][0]), 1)
            self.assertEqual(get(result, program.registers['output_distances'][0]), 0)

    def test_signed_extremes_negative_intermediate_products_and_ties(self):
        values = (-2, -2, 1, 1)
        for kind in ('RAW', 'PAIR'):
            for grouped in (False, True):
                program = build_polynomial_knn(MemorySpec(kind, 4, 2, signed=True), 2, 2, grouped_pairs=grouped)
                for query in ((-2, -2), (1, 1), (-2, 1), (1, -2), (-1, 0), (0, -1)):
                    self.assert_contract(program, values, query, fill=7)
        tied = build_polynomial_knn(MemorySpec('PAIR', 4, 2, signed=True), 2, 2, grouped_pairs=True)
        self.assert_contract(tied, (1, 1, 1, 1), (-2, -2), fill=3)

    def test_odd_series_length_window_boundaries_and_singleton_group(self):
        values = (-2, -2, 1, 1, 0)
        for length in (1, 2, 3, 4, 5):
            k = min(2, len(values) - length + 1)
            query = tuple((-2 if j % 2 else 1 for j in range(length)))
            for grouped in (False, True):
                program = build_polynomial_knn(MemorySpec('PAIR', 5, 2, signed=True), length, k, grouped_pairs=grouped)
                self.assert_contract(program, values, query, fill=5)

    def test_single_sample_and_one_bit_native_extremes(self):
        for (signed, candidates) in ((False, (0, 1)), (True, (-1, 0))):
            spec = MemorySpec('PAIR', 1, 1, signed=signed)
            for grouped in (False, True):
                program = build_polynomial_knn(spec, 1, 1, grouped_pairs=grouped)
                for sample in candidates:
                    for query in candidates:
                        self.assert_contract(program, (sample,), (query,), fill=1)
            multiple = build_polynomial_knn(MemorySpec('PAIR', 4, 1, signed=signed), 2, 2, grouped_pairs=True)
            self.assert_contract(multiple, (candidates[0], candidates[0], candidates[1], candidates[1]), (candidates[1], candidates[0]), fill=3)

    def test_joint_quantum_dataset_query_and_arbitrary_output_superposition(self):
        spec = MemorySpec('PAIR', 5, 2, signed=True)
        program = build_polynomial_knn(spec, 3, 2, grouped_pairs=True)
        (inputs, expected_outputs) = ({}, {})
        for (values, query, amplitude) in (((-2, -2, 1, 1, 0), (-2, 1, 0), 1), ((1, 1, 0, 0, -1), (1, -2, 1), 1j), ((0, 0, -1, -1, 1), (-1, 0, -2), -1), ((-1, -1, -2, -2, 1), (0, 1, -1), -1j)):
            (initial, expected) = case_states(program, values, query, fill=7)
            (inputs[initial], expected_outputs[expected]) = (amplitude, amplitude)
        self.assertEqual(program.circuit.run_sparse(inputs), expected_outputs)

    def test_grouped_encoder_to_query_lifecycle(self):
        spec = MemorySpec('PAIR', 5, 2, signed=True)
        (values, query) = ((-2, -2, 1, 1, 0), (-2, 1, 0))
        original = build_polynomial_knn(spec, 3, 2, grouped_pairs=True)
        (initial, expected) = case_states(original, values, query, fill=5)
        lifecycle = build_lifecycle(original)
        lifecycle_initial = original_integer(values, spec.w)
        lifecycle_expected = 0
        for (name, old) in original.registers.items():
            new = lifecycle.registers[name]
            pairs = ((old, new),) if not old or isinstance(old[0], int) else tuple(zip(old, new))
            for (old_word, new_word) in pairs:
                if name != 'memory':
                    lifecycle_initial = put(lifecycle_initial, new_word, get(initial, old_word))
                lifecycle_expected = put(lifecycle_expected, new_word, get(expected, old_word))
        self.assertEqual(lifecycle.circuit.run_basis(lifecycle_initial), lifecycle_expected)

    def test_existing_full_width_control_has_the_same_answers(self):
        spec = MemorySpec('PAIR', 4, 2, signed=False)
        values = (0, 0, 3, 3)
        baseline = build_knn(spec, 2, 2)
        polynomial = build_polynomial_knn(spec, 2, 2)
        grouped = build_polynomial_knn(spec, 2, 2, grouped_pairs=True)
        for query in ((0, 3), (3, 0), (1, 1)):
            for program in (baseline, polynomial, grouped):
                self.assert_contract(program, values, query, fill=7)
if __name__ == '__main__':
    unittest.main()
