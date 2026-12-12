import unittest
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from nativeqknn.ir import get, put
from nativeqknn.memory import MemorySpec
from nativeqknn.residual_query import build_residual_knn

class ResidualCompiledTests(unittest.TestCase):

    def test_tiny_signed_quantum_memory_query_and_distance_callback_phases(self):
        spec = MemorySpec('PREFIX', 1, 1, signed=True, residual_bits=0)
        program = build_residual_knn(spec, 1, 1)
        self.assertTrue(program.metadata['residual_optimization_applied'])
        self.assertEqual(program.metadata['distance_restoration'], 'inside_one_sort_compute_copy_uncompute')
        width = program.circuit.n_qubits
        self.assertLessEqual(width, 16)
        memory = program.registers['memory'][0]
        query = program.registers['query'][0][0]
        identifier = program.registers['output_ids'][0][0]
        distance = program.registers['output_distances'][0][0]
        preparation = QuantumCircuit(width)
        preparation.h(memory)
        preparation.s(memory)
        preparation.h(query)
        preparation.t(query)
        preparation.cx(memory, query)
        preparation.h(identifier)
        preparation.t(identifier)
        preparation.h(distance)
        preparation.s(distance)
        initial = Statevector.from_instruction(preparation)
        expected = np.zeros_like(initial.data)
        for (basis, amplitude) in enumerate(initial.data):
            if amplitude == 0:
                continue
            original_value = -get(basis, (memory,))
            query_value = -get(basis, (query,))
            answer = (original_value - query_value) ** 2
            result = put(basis, (distance,), get(basis, (distance,)) ^ answer)
            expected[result] += amplitude
        actual = initial.evolve(program.circuit.qiskit(decompose=True))
        self.assertTrue(np.allclose(actual.data, expected, rtol=0, atol=1e-10))
if __name__ == '__main__':
    unittest.main()
