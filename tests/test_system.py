from itertools import product
import unittest
from nativeqknn.ir import Circuit, get, put
from nativeqknn.memory import MemorySpec, build_encoder
from nativeqknn.system import build_knn, build_lifecycle, build_point

def packed_integer(spec, values):
    return sum((bit << index for (index, bit) in enumerate(spec.encode_values(values))))

def raw_integer(spec, values):
    mask = (1 << spec.w) - 1
    return sum(((value & mask) << index * spec.w for (index, value) in enumerate(values)))

def query_case(program, values, query_or_address, fill=0):
    (regs, spec) = (program.registers, program.spec)
    initial = put(0, regs['memory'], packed_integer(spec, values))
    if program.operation == 'point':
        address = int(query_or_address)
        initial = put(initial, regs['address'], address)
        initial = put(initial, regs['output'], fill & (1 << spec.w) - 1)
        value = values[address] & (1 << spec.w) - 1 if address < spec.n else 0
        expected = put(initial, regs['output'], get(initial, regs['output']) ^ value)
        return (initial, expected)
    query = tuple(query_or_address)
    for (register, value) in zip(regs['query'], query):
        initial = put(initial, register, value & (1 << spec.w) - 1)
    for register in (*regs['output_ids'], *regs['output_distances']):
        initial = put(initial, register, fill & (1 << len(register)) - 1)
    ranked = sorted(((sum(((values[start + offset] - value) ** 2 for (offset, value) in enumerate(query))), start) for start in range(len(values) - len(query) + 1)))[:program.metadata['k']]
    expected = initial
    for ((distance, identifier), id_register, distance_register) in zip(ranked, regs['output_ids'], regs['output_distances']):
        expected = put(expected, id_register, get(initial, id_register) ^ identifier)
        expected = put(expected, distance_register, get(initial, distance_register) ^ distance)
    return (initial, expected)

def register_pairs(old, new):
    if not old:
        return ()
    if isinstance(old[0], int):
        return ((old, new),)
    return tuple((pair for (left, right) in zip(old, new) for pair in register_pairs(left, right)))

class CompleteSystemTests(unittest.TestCase):

    def assert_basis_contract(self, program, values, query, fill=0):
        (initial, expected) = query_case(program, values, query, fill)
        self.assertEqual(program.circuit.run_basis(initial), expected)

    def assert_lifecycle_contract(self, program, values, query, fill=0):
        (initial, expected) = query_case(program, values, query, fill)
        lifecycle = build_lifecycle(program)
        life_initial = raw_integer(program.spec, values)
        life_expected = 0
        raw_wires = set(range(program.spec.n * program.spec.w))
        for (name, registers) in program.registers.items():
            for (old, new) in register_pairs(registers, lifecycle.registers[name]):
                if name != 'memory':
                    self.assertTrue(raw_wires.isdisjoint(new))
                    life_initial = put(life_initial, new, get(initial, old))
                life_expected = put(life_expected, new, get(expected, old))
        self.assertEqual(lifecycle.circuit.run_basis(life_initial), life_expected)

    def assert_all_encoded_inputs(self, spec):
        (encoder, packed, cleared) = build_encoder(spec)
        inverse = Circuit()
        inverse.alloc(encoder.n_qubits)
        inverse.extend(reversed(encoder.gates))
        self.assertEqual(len(packed), spec.storage_qubits)
        self.assertEqual(set(packed) | set(cleared), set(range(spec.n * spec.w)))
        self.assertFalse(set(packed) & set(cleared))
        for code in range(1 << spec.storage_qubits):
            bits = tuple((code >> bit & 1 for bit in range(spec.storage_qubits)))
            values = spec.decode_values(bits)
            self.assertTrue(spec.supports(values))
            self.assertEqual(spec.encode_values(values), bits)
            raw = raw_integer(spec, values)
            encoded = encoder.run_basis(raw)
            self.assertEqual(encoded, put(0, packed, code))
            self.assertEqual(get(encoded, cleared), 0)
            self.assertEqual(inverse.run_basis(encoded), raw)

    def test_every_affine_encoder_input_n4_w1(self):
        self.assert_all_encoded_inputs(MemorySpec('GF2_ADDRESS_AFFINE', 4, 1, signed=False))

    def test_every_pivot_encoder_input_and_point_n4_w1(self):
        spec = MemorySpec('GF2_PIVOT', 4, 1, signed=False)
        self.assert_all_encoded_inputs(spec)
        point = build_point(spec)
        coefficient = MemorySpec('GF2_ADDRESS_AFFINE', 4, 1, signed=False)
        self.assertEqual(spec.storage_qubits, coefficient.storage_qubits)
        for code in range(1 << spec.storage_qubits):
            values = spec.decode_values(tuple((code >> bit & 1 for bit in range(spec.storage_qubits))))
            self.assertTrue(coefficient.supports(values))
            for address in range(4):
                for fill in range(2):
                    self.assert_basis_contract(point, values, address, fill)

    def test_every_prefix_encoder_input_n4_w2_r1(self):
        self.assert_all_encoded_inputs(MemorySpec('PREFIX', 4, 2, signed=False, residual_bits=1))

    def test_point_every_family_dataset_address_and_arbitrary_output(self):
        for spec in (MemorySpec('GF2_ADDRESS_AFFINE', 4, 1, signed=False), MemorySpec('PREFIX', 4, 2, signed=False, residual_bits=1)):
            program = build_point(spec)
            for code in range(1 << spec.storage_qubits):
                values = spec.decode_values(tuple((code >> bit & 1 for bit in range(spec.storage_qubits))))
                for address in range(spec.n):
                    for fill in range(1 << spec.w):
                        self.assert_basis_contract(program, values, address, fill)

    def test_joint_dataset_address_superposition_and_relative_phases(self):
        spec = MemorySpec('GF2_ADDRESS_AFFINE', 4, 2, signed=False)
        program = build_point(spec)
        cases = (([0, 1, 2, 3], 0, 2, 1), ([3, 2, 1, 0], 1, 1, 1j), ([1, 1, 0, 0], 2, 3, -1), ([2, 2, 2, 2], 3, 0, -1j))
        (inputs, outputs) = ({}, {})
        for (values, address, fill, amplitude) in cases:
            (initial, expected) = query_case(program, values, address, fill)
            (inputs[initial], outputs[expected]) = (amplitude, amplitude)
        self.assertEqual(program.circuit.run_sparse(inputs), outputs)

    def test_unsigned_knn_k1_k2_against_original_values(self):
        tables = ([0, 1, 2, 3], [3, 2, 1, 0], [1, 1, 0, 0])
        for k in (1, 2):
            for kind in ('RAW', 'GF2_ADDRESS_AFFINE'):
                program = build_knn(MemorySpec(kind, 4, 2, signed=False), 2, k)
                for values in tables:
                    for (index, query) in enumerate(product(range(4), repeat=2)):
                        self.assert_basis_contract(program, values, query, fill=index)

    def test_signed_extremes_and_ties(self):
        for k in (1, 2):
            for kind in ('RAW', 'GF2_ADDRESS_AFFINE'):
                program = build_knn(MemorySpec(kind, 4, 2, signed=True), 2, k)
                for values in ([-2, -1, 0, 1], [-1, 1, -1, 1]):
                    for query in ((-2, -2), (1, 1), (0, 0), (-1, 1)):
                        self.assert_basis_contract(program, values, query, fill=7)

    def test_pivot_exact_knn_signed_unsigned_and_lifecycle(self):
        for (signed, values, queries) in ((False, [0, 1, 2, 3], ((0, 0), (3, 3), (1, 2))), (True, [-1, 1, -1, 1], ((-2, -2), (1, 1), (0, 0)))):
            spec = MemorySpec('GF2_PIVOT', 4, 2, signed=signed)
            for k in (1, 2):
                program = build_knn(spec, 2, k)
                for query in queries:
                    self.assert_basis_contract(program, values, query, fill=7)
            self.assert_lifecycle_contract(build_point(spec), values, 3, fill=3)
            self.assert_lifecycle_contract(build_knn(spec, 2, 2), values, queries[0], fill=5)

    def test_joint_dataset_query_knn_superposition(self):
        program = build_knn(MemorySpec('GF2_ADDRESS_AFFINE', 4, 2, signed=True), 2, 2)
        cases = (([-2, -1, 0, 1], (-2, 1), 1), ([-1, 1, -1, 1], (0, 0), 1j), ([1, 0, -1, -2], (1, -2), -1), ([0, 0, 0, 0], (-1, 1), -1j))
        (inputs, outputs) = ({}, {})
        for (values, query, amplitude) in cases:
            (initial, expected) = query_case(program, values, query, fill=5)
            (inputs[initial], outputs[expected]) = (amplitude, amplitude)
        self.assertEqual(program.circuit.run_sparse(inputs), outputs)

    def test_public_exception_residuals(self):
        spec = MemorySpec('GF2_ADDRESS_AFFINE', 8, 2, signed=False, exceptions=(3,))
        values = [0, 1, 2, 0, 0, 1, 2, 3]
        self.assertTrue(spec.supports(values))
        (encoder, packed, cleared) = build_encoder(spec)
        encoded = encoder.run_basis(raw_integer(spec, values))
        self.assertEqual(encoded, put(0, packed, packed_integer(spec, values)))
        self.assertEqual(get(encoded, cleared), 0)
        point = build_point(spec)
        for address in range(8):
            self.assert_basis_contract(point, values, address, fill=3)
        knn = build_knn(spec, 2, 1)
        for query in ((0, 0), (3, 3)):
            self.assert_basis_contract(knn, values, query, fill=5)

    def test_pivot_public_exception_and_quantum_point(self):
        spec = MemorySpec('GF2_PIVOT', 8, 2, signed=False, exceptions=(3,))
        values = [0, 1, 2, 0, 0, 1, 2, 3]
        self.assertTrue(spec.supports(values))
        (encoder, packed, cleared) = build_encoder(spec)
        encoded = encoder.run_basis(raw_integer(spec, values))
        self.assertEqual(encoded, put(0, packed, packed_integer(spec, values)))
        self.assertEqual(get(encoded, cleared), 0)
        point = build_point(spec)
        (inputs, outputs) = ({}, {})
        for address in range(8):
            self.assert_basis_contract(point, values, address, fill=3)
        for (address, amplitude) in ((0, 1), (3, 1j), (5, -1), (7, -1j)):
            (initial, expected) = query_case(point, values, address, fill=2)
            (inputs[initial], outputs[expected]) = (amplitude, amplitude)
        self.assertEqual(point.circuit.run_sparse(inputs), outputs)
        self.assert_basis_contract(build_knn(spec, 2, 1), values, (0, 3), fill=5)

    def test_nonpower_raw_and_prefix_invalid_addresses(self):
        values = [2, 3, 2]
        for spec in (MemorySpec('RAW', 3, 2, signed=False), MemorySpec('PREFIX', 3, 2, signed=False, residual_bits=1)):
            point = build_point(spec)
            for address in range(4):
                for fill in range(4):
                    self.assert_basis_contract(point, values, address, fill)
            knn = build_knn(spec, 2, 2)
            for query in ((0, 3), (2, 2), (3, 0)):
                self.assert_basis_contract(knn, values, query, fill=3)

    def test_raw_encoder_to_query_lifecycle_with_live_external_inputs(self):
        fixtures = ((MemorySpec('RAW', 4, 2, signed=False), [2, 3, 2, 3]), (MemorySpec('PREFIX', 4, 2, signed=False, residual_bits=1), [2, 3, 2, 3]), (MemorySpec('GF2_ADDRESS_AFFINE', 4, 2, signed=False), [0, 1, 2, 3]))
        for (spec, values) in fixtures:
            self.assert_lifecycle_contract(build_point(spec), values, 3, fill=3)
            self.assert_lifecycle_contract(build_knn(spec, 2, 2), values, (3, 0), fill=5)

    def test_decompress_control_exact_queries_and_cleanup(self):
        spec = MemorySpec('GF2_ADDRESS_AFFINE', 4, 2, signed=False)
        values = [0, 1, 2, 3]
        point = build_point(spec, decompress=True)
        for address in range(4):
            self.assert_basis_contract(point, values, address, fill=2)
        knn = build_knn(spec, 2, 2, decompress=True)
        for query in ((0, 0), (3, 3), (1, 2)):
            self.assert_basis_contract(knn, values, query, fill=5)
if __name__ == '__main__':
    unittest.main()
