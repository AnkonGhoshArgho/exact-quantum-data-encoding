import random
import unittest
from nativeqknn.correctness import execute_columns, columns_to_state
from nativeqknn.ir import Circuit
from nativeqknn.resource_optimizer_pilot import cancel_commuting, certify_rccx, compiled_metrics, compiled_qiskit, relative_phase_envelope, cancel_in_envelope

class ResourceOptimizerTests(unittest.TestCase):

    def test_commuting_cancellation_matches_all_basis_inputs(self):
        rng = random.Random(20261208)
        for _ in range(64):
            circuit = Circuit()
            circuit.alloc(5)
            for _ in range(36):
                arity = rng.randrange(1, 4)
                wires = rng.sample(range(5), arity)
                circuit.gates.append((('x', 'cx', 'ccx')[arity - 1], *wires))
            compact = Circuit()
            compact.alloc(5)
            compact.gates = cancel_commuting(circuit.gates)
            self.assertLessEqual(len(compact.gates), len(circuit.gates))
            initial = list(range(32))
            self.assertEqual(execute_columns(circuit, initial), execute_columns(compact, initial))

    def test_only_safe_commutation_is_used(self):
        self.assertEqual(cancel_commuting([('cx', 0, 2), ('ccx', 1, 0, 3), ('cx', 0, 2)]), [('ccx', 0, 1, 3)])
        blocked = [('cx', 0, 1), ('cx', 1, 2), ('cx', 0, 1)]
        self.assertEqual(cancel_commuting(blocked), blocked)
        repeated = [('cx', 0, 1), ('x', 2), ('cx', 0, 1), ('x', 2)]
        self.assertEqual(cancel_commuting(repeated), [])
        self.assertEqual(cancel_commuting(repeated, window=1), repeated)

    def test_local_relative_phase_monomial_is_certified_exactly(self):
        self.assertEqual(certify_rccx()['status'], 'PASS')

    def test_full_phase_sensitive_unitary_matches_for_certified_envelope(self):
        import numpy as np
        from qiskit.quantum_info import Operator
        c = Circuit()
        c.alloc(5)
        c.ccx(0, 1, 2)
        c.cx(2, 3)
        c.ccx(0, 2, 3)
        c.cx(3, 4)
        c.ccx(0, 2, 3)
        c.cx(2, 3)
        c.ccx(0, 1, 2)
        cert = relative_phase_envelope(c, (4,))
        self.assertTrue(cert['eligible'])
        actual = Operator(compiled_qiskit(c, (4,), relative=True)).data
        expected = np.zeros_like(actual)
        columns = execute_columns(c, list(range(32)))
        for basis in range(32):
            expected[columns_to_state(columns, basis), basis] = 1
        self.assertTrue(np.allclose(actual, expected, atol=1e-12, rtol=0))
        (before, after) = (compiled_metrics(c, (4,)), compiled_metrics(c, (4,), relative=True))
        self.assertLess(after['t_count'], before['t_count'])
        self.assertLess(after['clifford_t_gates'], before['clifford_t_gates'])

    def test_context_certificate_rejects_unmatched_or_nonidentity_middle(self):
        for (gates, output) in (([('ccx', 0, 1, 2)], (3,)), ([('ccx', 0, 1, 2), ('x', 3), ('cx', 2, 4), ('ccx', 0, 1, 2)], (4,)), ([('ccx', 0, 1, 2), ('cx', 4, 3), ('ccx', 0, 1, 2)], (4,))):
            c = Circuit()
            c.alloc(5)
            c.gates = gates
            self.assertFalse(relative_phase_envelope(c, output)['eligible'])
            self.assertEqual(compiled_metrics(c, output, relative=True)['clifford_t_gates'], c.metrics()['clifford_t_gates'])

    def test_multiple_interacting_relative_phase_computations_match_full_unitary(self):
        import numpy as np
        from qiskit.quantum_info import Operator
        c = Circuit()
        c.alloc(5)
        c.ccx(0, 1, 2)
        c.ccx(1, 2, 3)
        c.cx(3, 4)
        c.ccx(1, 2, 3)
        c.ccx(0, 1, 2)
        self.assertEqual(relative_phase_envelope(c, (4,))['paired_toffolis'], 2)
        actual = Operator(compiled_qiskit(c, (4,), relative=True)).data
        expected = Operator(c.qiskit()).data
        self.assertTrue(np.allclose(actual, expected, atol=1e-12, rtol=0))
        with self.assertRaisesRegex(ValueError, 'outside circuit'):
            relative_phase_envelope(c, (5,))

    def test_cancellation_can_preserve_the_compilation_envelope(self):
        import numpy as np
        from qiskit.quantum_info import Operator
        c = Circuit()
        c.alloc(5)
        prefix = [('ccx', 0, 1, 2), ('x', 3), ('cx', 0, 3), ('x', 3)]
        c.gates = prefix + [('cx', 2, 4)] + list(reversed(prefix))
        compact = Circuit()
        compact.alloc(5)
        compact.gates = cancel_in_envelope(c, (4,))
        self.assertLess(len(compact.gates), len(c.gates))
        self.assertTrue(relative_phase_envelope(compact, (4,))['eligible'])
        self.assertTrue(np.allclose(Operator(compiled_qiskit(compact, (4,), relative=True)).data, Operator(c.qiskit()).data, atol=1e-12, rtol=0))
