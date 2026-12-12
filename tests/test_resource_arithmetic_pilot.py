from itertools import product
import unittest
from nativeqknn import arithmetic, residual_arithmetic, system
from nativeqknn.cli import _construct
from nativeqknn.correctness import _remap_witness, _witnesses, assert_basis_batch
from nativeqknn.ir import Circuit
from nativeqknn.memory import MemorySpec
from nativeqknn.resource_arithmetic_pilot import MODES, arithmetic_optimization, square_add, squared_difference_add_signed
from nativeqknn.system import build_lifecycle

class ResourceArithmeticPilotTests(unittest.TestCase):

    def test_exhaustive_modular_squares_with_arbitrary_accumulators(self):
        for width in range(1, 4):
            for (acc_width, signed, subtract, shift, mode) in product(range(1, 2 * width + 1), (False, True), (False, True), (0, 1), MODES):
                circuit = Circuit()
                (value, accumulator) = (circuit.alloc(width), circuit.alloc(acc_width))
                square_add(circuit, value, accumulator, signed=signed, subtract=subtract, shift=shift, mode=mode)
                witnesses = []
                for (word, initial) in product(range(1 << width), range(1 << acc_width)):
                    number = word - (1 << width) if signed and word >> width - 1 else word
                    answer = (initial + (-1 if subtract else 1) * number ** 2 * (1 << shift)) % (1 << acc_width)
                    witnesses.append((word | initial << width, word | answer << width, (width, acc_width, signed, subtract, shift, mode, word, initial)))
                assert_basis_batch(circuit, witnesses)

    def test_wider_exact_boundaries(self):
        for (width, signed, subtract, mode) in product((4, 8, 16), (False, True), (False, True), MODES):
            circuit = Circuit()
            circuit.alloc(width)
            circuit.alloc(2 * width + 1)
            square_add(circuit, range(width), range(width, 3 * width + 1), signed=signed, subtract=subtract, shift=1, mode=mode)
            witnesses = []
            acc_width = 2 * width + 1
            for (word, initial) in product((0, 1, (1 << width) - 1, 1 << width - 1, (1 << width - 1) - 1), (0, 1, (1 << acc_width) - 1)):
                number = word - (1 << width) if signed and word >> width - 1 else word
                answer = (initial + (-1 if subtract else 1) * number ** 2 * 2) % (1 << acc_width)
                witnesses.append((word | initial << width, word | answer << width, (width, signed, subtract, mode, word, initial)))
            assert_basis_batch(circuit, witnesses)

    def test_signed_difference_without_absolute_value_exhaustively(self):
        for (width, signed, mode) in product(range(1, 4), (False, True), MODES):
            circuit = Circuit()
            (left, right) = (circuit.alloc(width), circuit.alloc(width))
            acc_width = (((1 << width) - 1) ** 2).bit_length()
            accumulator = circuit.alloc(acc_width)
            squared_difference_add_signed(circuit, left, right, accumulator, signed=signed, mode=mode)
            witnesses = []
            for (a, b, initial) in product(range(1 << width), range(1 << width), range(1 << acc_width)):
                av = a - (1 << width) if signed and a >> width - 1 else a
                bv = b - (1 << width) if signed and b >> width - 1 else b
                answer = (initial + (av - bv) ** 2) % (1 << acc_width)
                witnesses.append((a | b << width | initial << 2 * width, a | b << width | answer << 2 * width, (width, signed, mode, a, b, initial)))
            assert_basis_batch(circuit, witnesses)

    def test_context_restores_aliases_even_after_error(self):

        def functions():
            return (arithmetic.multiply_add, residual_arithmetic.multiply_add, residual_arithmetic.unsigned_multiply_add, arithmetic.squared_difference_add, system.squared_difference_add)
        before = functions()
        for avoid_abs in (False, True):
            with self.assertRaisesRegex(RuntimeError, 'pilot sentinel'):
                with arithmetic_optimization(avoid_absolute_value=avoid_abs):
                    self.assertIsNot(arithmetic.multiply_add, before[0])
                    if avoid_abs:
                        self.assertIsNot(system.squared_difference_add, before[-1])
                    raise RuntimeError('pilot sentinel')
            self.assertEqual(functions(), before)

    def test_general_products_keep_original_gate_schedule(self):
        for mode in MODES:
            (baseline, pilot) = (Circuit(), Circuit())
            for circuit in (baseline, pilot):
                circuit.alloc(3)
                circuit.alloc(2)
                circuit.alloc(5)
            residual_arithmetic.multiply_add(baseline, (0, 1, 2), (3, 4), (5, 6, 7, 8, 9), left_signed=True, right_signed=True, subtract=True)
            with arithmetic_optimization(mode):
                residual_arithmetic.multiply_add(pilot, (0, 1, 2), (3, 4), (5, 6, 7, 8, 9), left_signed=True, right_signed=True, subtract=True)
            self.assertEqual(pilot.gates, baseline.gates)
            self.assertEqual(pilot.n_qubits, baseline.n_qubits)

    def test_small_complete_systems_and_raw_lifecycle(self):
        cases = ((MemorySpec('RAW', 3, 3, True), 'RAW', [-4, 3, -4]), (MemorySpec('PREFIX', 4, 4, True, residual_bits=1), 'PREFIX_RESIDUAL', [-8, -7, -7, -8]), (MemorySpec('PAIR', 4, 3, True), 'PAIR_GROUPED', [-4, -4, 3, 3]), (MemorySpec('GF2_ADDRESS_AFFINE', 4, 3, True), 'GF2_ADDRESS_AFFINE', [0, 1, 2, 3]))
        for (mode, avoid_abs, (spec, method, values)) in product(MODES, (False, True), cases):
            with arithmetic_optimization(mode, avoid_absolute_value=avoid_abs):
                program = _construct(spec, method, 'knn', 2, 2)
            lifecycle = build_lifecycle(program)
            (low, high) = (-(1 << spec.w - 1), (1 << spec.w - 1) - 1)
            job = {'schema': spec.schema_json(), 'datasets': [values], 'queries': [[0, 0], [low, high]], 'exhaustive_queries': False, 'window_length': 2, 'k': 2}
            witnesses = list(_witnesses(program, job))
            assert_basis_batch(program.circuit, witnesses)
            assert_basis_batch(lifecycle.circuit, [_remap_witness(lifecycle, program, witness, values) for witness in witnesses])

    def test_argument_rejections(self):
        circuit = Circuit()
        circuit.alloc(8)
        for (value, acc, kwargs) in (((0, 0), (1,), {}), ((0,), (), {}), ((0,), (0,), {}), ((0,), (1,), {'shift': -1}), ((0,), (1,), {'shift': 0.5}), ((0,), (1,), {'mode': 'approximate'})):
            with self.assertRaises(ValueError):
                square_add(circuit, value, acc, **kwargs)
if __name__ == '__main__':
    unittest.main()
