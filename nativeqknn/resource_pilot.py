from contextlib import ExitStack, contextmanager
from . import cli, correctness, correctness_quantum
from .resource_arithmetic_pilot import arithmetic_optimization
from .resource_selection_pilot import selection_optimization
from .resource_optimizer_pilot import cancel_commuting, compiled_qiskit, compiled_metrics, cancel_in_envelope
VARIANTS = {'baseline': {}, 'square_rows': {'arithmetic': 'symmetric_rows'}, 'signed_square': {'arithmetic': 'symmetric_rows', 'avoid_absolute_value': True}, 'square_increments': {'arithmetic': 'controlled_increments'}, 'inplace_bitonic': {'selection': 'inplace_bitonic'}, 'pruned_odd_even': {'selection': 'pruned_odd_even'}, 'combined': {'arithmetic': 'symmetric_rows', 'avoid_absolute_value': True, 'selection': 'pruned_odd_even'}, 'combined_cancel': {'arithmetic': 'symmetric_rows', 'avoid_absolute_value': True, 'selection': 'pruned_odd_even', 'cancel': True}, 'combined_relative': {'arithmetic': 'symmetric_rows', 'avoid_absolute_value': True, 'selection': 'pruned_odd_even', 'relative': True}, 'combined_cancel_relative': {'arithmetic': 'symmetric_rows', 'avoid_absolute_value': True, 'selection': 'pruned_odd_even', 'cancel': True, 'relative': True}, 'combined_envelope_relative': {'arithmetic': 'symmetric_rows', 'avoid_absolute_value': True, 'selection': 'pruned_odd_even', 'envelope_cancel': True, 'relative': True}}

def _outputs(program):
    names = ('output',) if program.operation == 'point' else ('output_ids', 'output_distances')
    return tuple((q for name in names for q in correctness._flatten(program.registers[name])))

@contextmanager
def optimization_context(configuration):
    with ExitStack() as stack:
        if configuration.get('arithmetic'):
            stack.enter_context(arithmetic_optimization(configuration['arithmetic'], avoid_absolute_value=configuration.get('avoid_absolute_value', False)))
        stack.enter_context(selection_optimization(configuration.get('selection', 'baseline')))
        yield

def dense_checks(variant, seed):
    import numpy as np
    from qiskit.quantum_info import Statevector
    wanted = {'coherent_raw_signed_top_two', 'coherent_residual_full_unsigned', 'coherent_residual_zero_width_extension', 'coherent_pair_grouped_top_two'}
    configuration = VARIANTS[variant]
    reports = []
    for definition in correctness_quantum.plan_quantum_checks('full'):
        if definition['id'] not in wanted:
            continue
        with optimization_context(configuration):
            (circuit, registers, metadata, _) = correctness_quantum._build(definition)
        if configuration.get('cancel'):
            circuit.gates = cancel_commuting(circuit.gates)
        if circuit.n_qubits > 20:
            raise AssertionError('tiny dense check exceeded hard allocation bound')
        pairs = list(correctness_quantum._independent_pairs(definition, registers, metadata))
        if len({a for (a, b) in pairs}) != len(pairs) or len({b for (a, b) in pairs}) != len(pairs):
            raise AssertionError('dense independent oracle mapping was not injective')
        rng = np.random.default_rng(seed)
        amplitudes = rng.normal(size=len(pairs)) + 1j * rng.normal(size=len(pairs))
        amplitudes /= np.linalg.norm(amplitudes)
        initial = np.zeros(1 << circuit.n_qubits, dtype=complex)
        expected = np.zeros_like(initial)
        for ((before, after), amplitude) in zip(pairs, amplitudes):
            (initial[before], expected[after]) = (amplitude, amplitude)
        outputs = tuple((q for name in ('output_ids', 'output_distances') for q in correctness._flatten(registers[name])))
        if configuration.get('envelope_cancel'):
            circuit.gates = cancel_in_envelope(circuit, outputs)
        actual = Statevector(initial).evolve(compiled_qiskit(circuit, outputs, relative=configuration.get('relative', False))).data
        error = float(np.max(np.abs(actual - expected)))
        if not np.allclose(actual, expected, atol=1e-10, rtol=0):
            raise AssertionError(f"phase-sensitive full circuit failed: {variant}, {definition['id']}: {error}")
        reports.append({'variant': variant, 'fixture': definition['id'], 'status': 'PASS', 'qubits': circuit.n_qubits, 'input_support': len(pairs), 'amplitudes_compared': len(actual), 'maximum_amplitude_error': error, 'relative_phase_certificate': compiled_metrics(circuit, outputs, relative=configuration.get('relative', False))['relative_phase_certificate']})
    if {report['fixture'] for report in reports} != wanted or len(reports) != 4:
        raise AssertionError('compiled coherent fixture coverage changed or was incomplete')
    return reports
