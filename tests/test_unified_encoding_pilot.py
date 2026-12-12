from itertools import product
import unittest
from nativeqknn.correctness_reference import native_bounds, write_word, read_word
from nativeqknn.unified_encoding_pilot import JointPrefixPairSpec, build_joint_query, check_joint

class UnifiedEncodingTests(unittest.TestCase):

    def test_dimensions_packing_and_point_lookup_exhaustive_tiny(self):
        for n in (1, 2, 3):
            for w in (1, 2):
                for signed in (False, True):
                    (low, high) = native_bounds(w, signed)
                    for residual in range(w + 1):
                        spec = JointPrefixPairSpec(n, w, signed, residual)
                        records = [list(record) for record in product(range(low, high + 1), repeat=n) if spec.supports(record)]
                        self.assertEqual(len(records), 1 << spec.storage_qubits)
                        self.assertEqual({spec.pack(record) for record in records}, set(range(len(records))))
                        self.assertEqual(check_joint(spec, records, 'point')['status'], 'PASS')

    def test_knn_overlapping_windows_ties_and_signed_fallback(self):
        for signed in (False, True):
            for r in (0, 1, 2):
                spec = JointPrefixPairSpec(3, 2, signed, r)
                (low, high) = native_bounds(2, signed)
                records = [list(x) for x in product(range(low, high + 1), repeat=3) if spec.supports(x)]
                queries = list(product(range(low, high + 1), repeat=2))
                for kernel in ('PREFIX', 'PREFIX_RESIDUAL'):
                    for k in (1, 2):
                        result = check_joint(spec, records, 'knn', queries, 2, k, kernel)
                        self.assertEqual(result['status'], 'PASS')

    def test_joint_promise_rejects_missing_constraints_and_bad_native_queries(self):
        spec = JointPrefixPairSpec(4, 3, False, 1)
        for bad in ([0, 1, 0, 1], [0, 0, 4, 4], [0, 0, 0, 8], [False] * 4):
            self.assertFalse(spec.supports(bad))
            with self.assertRaises(ValueError):
                spec.pack(bad)
        with self.assertRaises(ValueError):
            check_joint(spec, [[0, 0, 1, 1]], 'knn', [[8]], 1, 1)
        with self.assertRaises(ValueError):
            JointPrefixPairSpec(4, 3, False, 4)

    def test_storage_strictness_boundaries(self):
        for n in (1, 2, 3, 4, 5):
            for r in range(4):
                spec = JointPrefixPairSpec(n, 3, True, r)
                (prefix, pair) = (3 - r + n * r, (n + 1) // 2 * 3)
                strict = spec.storage_qubits < prefix and spec.storage_qubits < pair
                self.assertEqual(strict, n >= 3 and 0 < r < 3)

    def test_actual_compiled_joint_knn_preserves_complex_phases(self):
        import numpy as np
        from qiskit.quantum_info import Statevector
        from nativeqknn.correctness import _flatten
        from nativeqknn.resource_optimizer_pilot import compiled_qiskit
        spec = JointPrefixPairSpec(2, 1, True, 1)
        program = build_joint_query(spec, 'knn', 1, 2)
        self.assertLessEqual(program.circuit.n_qubits, 20)
        regs = program.registers
        outputs = _flatten(regs['output_ids']) + _flatten(regs['output_distances'])
        pairs = []
        for (value, query, fill) in product((-1, 0), (-1, 0), range(1 << len(outputs))):
            before = write_word(0, regs['memory'], spec.pack([value, value]))
            before = write_word(before, regs['query'][0], query & 1)
            before = write_word(before, outputs, fill)
            after = before
            for (identifier, id_word, distance_word) in zip((0, 1), regs['output_ids'], regs['output_distances']):
                after = write_word(after, id_word, read_word(before, id_word) ^ identifier)
                after = write_word(after, distance_word, read_word(before, distance_word) ^ (value - query) ** 2)
            pairs.append((before, after))
        rng = np.random.default_rng(88)
        amplitudes = rng.normal(size=len(pairs)) + 1j * rng.normal(size=len(pairs))
        amplitudes /= np.linalg.norm(amplitudes)
        before = np.zeros(1 << program.circuit.n_qubits, dtype=complex)
        expected = np.zeros_like(before)
        for ((start, end), amplitude) in zip(pairs, amplitudes):
            (before[start], expected[end]) = (amplitude, amplitude)
        actual = Statevector(before).evolve(compiled_qiskit(program.circuit, outputs, relative=True)).data
        self.assertTrue(np.allclose(actual, expected, atol=1e-10, rtol=0))
