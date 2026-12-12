from __future__ import annotations
import itertools
import unittest
from nativeqknn.correctness import _witnesses, assert_basis_batch
from nativeqknn.ir import Circuit, get, put
from nativeqknn.memory import MemorySpec
from nativeqknn.resource_selection_pilot import TOPK_VARIANTS, odd_even_schedule, prefix_dependency_cone, selection_optimization
from nativeqknn.selection import id_width, topk_xor

def _selection(selector, count, k, width=2, output_width=None):
    c = Circuit()
    distances = [c.alloc(width) for _ in range(count)]
    ids = [c.alloc(id_width(count)) for _ in range(k)]
    outputs = [c.alloc(output_width or width) for _ in range(k)]
    if output_width is None:
        selector(c, distances, ids, outputs)
    else:

        def transform(circuit, score, target):
            for (source, destination) in zip(score, target):
                circuit.cx(source, destination)
            circuit.x(target[-1])
        selector(c, distances, ids, outputs, distance_transform=transform)
    return (c, distances, ids, outputs)

def _cases(distances, ids, outputs, values, transformed=False):
    for pattern in (0, 1, 2):
        initial = 0
        for (word, value) in zip(distances, values):
            initial = put(initial, word, value)
        for (rank, (iw, dw)) in enumerate(zip(ids, outputs)):
            iy = 0 if pattern == 0 else (1 << len(iw)) - 1 if pattern == 1 else rank % (1 << len(iw))
            dy = 0 if pattern == 0 else (1 << len(dw)) - 1 if pattern == 1 else rank % (1 << len(dw))
            initial = put(put(initial, iw, iy), dw, dy)
        expected = initial
        order = sorted(range(len(values)), key=lambda index: (values[index], index))
        for (index, iw, dw) in zip(order, ids, outputs):
            answer = values[index] ^ (1 << len(dw) - 1 if transformed else 0)
            expected = put(put(expected, iw, get(initial, iw) ^ index), dw, get(initial, dw) ^ answer)
        yield (initial, expected, {'values': values, 'output_pattern': pattern})

class TestResourceSelectionPilot(unittest.TestCase):

    def test_schedules_zero_one_principle_and_prefix_cone(self):
        for count in (1, 2, 4, 8):
            schedule = tuple(odd_even_schedule(count))
            for values in itertools.product((0, 1), repeat=count):
                for k in range(1, count + 1):
                    state = list(values)
                    for (left, right, ascending) in prefix_dependency_cone(schedule, k):
                        self.assertTrue(ascending)
                        (state[left], state[right]) = (min(state[left], state[right]), max(state[left], state[right]))
                    self.assertEqual(state[:k], sorted(values)[:k])

    def test_exhaustive_two_bit_all_counts_one_through_five_and_all_k(self):
        for (name, selector) in TOPK_VARIANTS.items():
            for count in range(1, 6):
                for k in range(1, count + 1):
                    (c, distances, ids, outputs) = _selection(selector, count, k)
                    witnesses = [witness for values in itertools.product(range(4), repeat=count) for witness in _cases(distances, ids, outputs, values)]
                    assert_basis_batch(c, witnesses)

    def test_arbitrary_outputs_exhaustive_for_two_one_bit_candidates(self):
        for selector in TOPK_VARIANTS.values():
            (c, distances, ids, outputs) = _selection(selector, 2, 2, width=1)
            output_wires = tuple((q for word in ids + outputs for q in word))
            witnesses = []
            for values in itertools.product(range(2), repeat=2):
                order = sorted(range(2), key=lambda index: (values[index], index))
                for target in range(1 << len(output_wires)):
                    initial = put(0, output_wires, target)
                    for (word, value) in zip(distances, values):
                        initial = put(initial, word, value)
                    expected = initial
                    for (rank, index) in enumerate(order):
                        expected = put(put(expected, ids[rank], get(initial, ids[rank]) ^ index), outputs[rank], get(initial, outputs[rank]) ^ values[index])
                    witnesses.append((initial, expected, {'values': values, 'target': target}))
            assert_basis_batch(c, witnesses)

    def test_width_changing_coherent_transform_and_complex_amplitudes(self):
        for selector in TOPK_VARIANTS.values():
            (c, distances, ids, outputs) = _selection(selector, 3, 2, width=2, output_width=3)
            witnesses = [witness for values in itertools.product(range(4), repeat=3) for witness in _cases(distances, ids, outputs, values, transformed=True)]
            assert_basis_batch(c, witnesses)
            selected = witnesses[::19]
            amplitudes = {before: complex(index + 1, -(index + 2)) for (index, (before, _, _)) in enumerate(selected)}
            expected = {after: amplitudes[before] for (before, after, _) in selected}
            self.assertEqual(c.run_sparse(amplitudes), expected)

    def test_pilot_context_restores_all_aliases_on_exception(self):
        from nativeqknn import pair_query, residual_query, selection, system
        modules = (selection, system, residual_query, pair_query)
        previous = [module.topk_xor for module in modules]
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with selection_optimization('pruned_odd_even'):
                self.assertTrue(all((module.topk_xor is TOPK_VARIANTS['pruned_odd_even'] for module in modules)))
                raise RuntimeError('intentional')
        self.assertEqual([module.topk_xor for module in modules], previous)

    def test_callback_cannot_read_original_positions_while_permuted(self):
        for selector in TOPK_VARIANTS.values():
            c = Circuit()
            distances = [c.alloc(1) for _ in range(2)]
            (ids, outputs) = ([c.alloc(1)], [c.alloc(1)])

            def incompatible_callback(builder, score, output):
                builder.cx(distances[1][0], output[0])
            with self.assertRaisesRegex(ValueError, 'another sorting-record wire'):
                selector(c, distances, ids, outputs, distance_transform=incompatible_callback)

    def test_literal_clifford_t_phase_on_tiny_superposition(self):
        import numpy as np
        from qiskit.quantum_info import Statevector
        selector = TOPK_VARIANTS['pruned_odd_even']
        (c, distances, ids, outputs) = _selection(selector, 2, 1, width=1)
        witnesses = [witness for values in itertools.product(range(2), repeat=2) for witness in _cases(distances, ids, outputs, values)]
        amplitudes = {before: complex(index + 1, index % 3 - 1) for (index, (before, _, _)) in enumerate(witnesses)}
        norm = sum((abs(value) ** 2 for value in amplitudes.values())) ** 0.5
        initial = np.zeros(1 << c.n_qubits, dtype=complex)
        expected = np.zeros_like(initial)
        for (before, after, _) in witnesses:
            initial[before] = amplitudes[before] / norm
            expected[after] = amplitudes[before] / norm
        actual = Statevector(initial).evolve(c.qiskit(decompose=True)).data
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)

    def test_end_to_end_signed_prefix_full_unsigned_prefix_and_pair(self):
        from nativeqknn.cli import _construct
        cases = [('RAW', MemorySpec('RAW', 3, 1, True), [[-1, 0, -1], [0, 0, 0]], 2, 2), ('PREFIX_RESIDUAL', MemorySpec('PREFIX', 3, 2, True, residual_bits=1), [[-2, -1, -2], [0, 1, 0]], 2, 2), ('PREFIX_RESIDUAL', MemorySpec('PREFIX', 1, 1, False, residual_bits=1), [[0], [1]], 1, 1), ('PAIR_GROUPED', MemorySpec('PAIR', 4, 1, True), [[0, 0, -1, -1], [-1, -1, -1, -1]], 2, 2)]
        for mode in TOPK_VARIANTS:
            for (method, spec, datasets, length, k) in cases:
                with selection_optimization(mode):
                    program = _construct(spec, method, 'knn', length, k)
                lo = -(1 << spec.w - 1) if spec.signed else 0
                hi = (1 << spec.w - int(spec.signed)) - 1
                job = {'schema': spec.schema_json(), 'datasets': datasets, 'k': k, 'queries': list(itertools.product(range(lo, hi + 1), repeat=length)), 'exhaustive_queries': True}
                assert_basis_batch(program.circuit, list(_witnesses(program, job)))

    def test_small_resource_savings(self):
        (baseline, *_) = _selection(topk_xor, 4, 1, width=5)
        for (name, selector) in TOPK_VARIANTS.items():
            (pilot, *_) = _selection(selector, 4, 1, width=5)
            self.assertLess(pilot.n_qubits, baseline.n_qubits, name)
            self.assertLess(len(pilot.gates), len(baseline.gates), name)
        (full, *_) = _selection(TOPK_VARIANTS['inplace_odd_even'], 8, 1, width=5)
        (pruned, *_) = _selection(TOPK_VARIANTS['pruned_odd_even'], 8, 1, width=5)
        self.assertLess(pruned.n_qubits, full.n_qubits)
        self.assertLess(len(pruned.gates), len(full.gates))
if __name__ == '__main__':
    unittest.main()
