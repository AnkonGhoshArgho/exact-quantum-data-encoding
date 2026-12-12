import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def load(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def verify_files():
    expected = load(ROOT / 'checksums.json')
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'File changed or missing: {name}')


def order(item):
    name, operations = item
    row = operations['knn']
    return (row['lifecycle_metrics']['clifford_t_gates'],
            row['lifecycle_metrics']['qubits'], row['payload_qubits'], name)


def averages(workloads, results):
    pairs = []
    for group in workloads['groups']:
        prefix = group['id'] + '.'
        joint = [(name, results['profiles'][prefix + name])
                 for name in group['public_authorized_names'] if name.startswith('JOINT_')]
        if not joint:
            continue
        name, operations = min(joint, key=order)
        base = results['profiles'][prefix + 'RAW']['knn']['lifecycle_metrics']
        selected = operations['knn']['lifecycle_metrics']
        pairs.append({'group': group['id'], 'selected': name,
                      'gates': Fraction(100 * (base['clifford_t_gates'] - selected['clifford_t_gates']), base['clifford_t_gates']),
                      'peak_qubits': Fraction(100 * (base['qubits'] - selected['qubits']), base['qubits'])})
    if len(pairs) != 150:
        raise AssertionError('The combined comparison requires all 150 compatible groups')
    summary = {'groups': len(pairs), 'cost': 'encoding plus one nearest-neighbor search',
               'selection': 'lowest gates, then peak qubits, stored data and method name',
               'weighting': 'equal weight per group, including ties and regressions'}
    for metric in ('gates', 'peak_qubits'):
        summary[metric + '_mean_percent_reduction'] = float(sum((row[metric] for row in pairs), Fraction()) / len(pairs))
    if (round(summary['gates_mean_percent_reduction'], 2),
            round(summary['peak_qubits_mean_percent_reduction'], 2)) != (12.98, 10.24):
        raise AssertionError('Average reductions differ from the report')
    return summary


def plot_data(workloads, results):
    figures = load(ROOT / 'results/figures.json')
    synthetic = workloads['plots']['synthetic']
    for name, metric in [('synthetic_gates', 'clifford_t_gates'), ('synthetic_qubits', 'qubits')]:
        figure = figures[name]
        values = [results['profiles'][synthetic + '.' + method]['knn']['lifecycle_metrics'][metric]
                  for method in figure['selected_methods']]
        if values != figure['values']:
            raise AssertionError(f'Plot values changed: {name}')
    for name, metric in [('real_gates', 'clifford_t_gates'), ('real_qubits', 'qubits')]:
        values = []
        for block in workloads['plots']['real']:
            for method in ('RAW', block['method']):
                values.append(results['profiles'][block['id'] + '.' + method]['knn']['lifecycle_metrics'][metric])
        if values != figures[name]['values']:
            raise AssertionError(f'Plot values changed: {name}')
    totals = Counter()
    for operations in results['profiles'].values():
        for row in operations.values():
            totals.update(row['basis_checks'])
    basis = figures['correctness_checks']['basis_checks']
    if [totals[key] for key in basis['counter_keys']] != basis['values']:
        raise AssertionError('Correctness counts differ from the source results')
    phase = results['phase']
    error = figures['correctness_checks']['phase_error']
    if not error['measured_error'] < error['tolerance'] or error['tolerance'] != phase['phase_tolerance']:
        raise AssertionError('Invalid compiled phase-error result')
    return figures


def construct(group, definition, operation):
    from nativeqknn.cli import _construct
    from nativeqknn.correctness import _memory_spec
    from nativeqknn.memory import build_encoder
    from nativeqknn.resource_optimizer_pilot import cancel_in_envelope
    from nativeqknn.resource_pilot import optimization_context, VARIANTS, _outputs
    from nativeqknn.system import build_lifecycle
    from nativeqknn.unified_encoding_pilot import JointPrefixPairSpec, build_joint_encoder, build_joint_lifecycle, build_joint_query

    shape = group['native_shape']
    if definition['representation'] == 'joint':
        spec = JointPrefixPairSpec(**definition['joint_spec'])
        program = build_joint_query(spec, operation, shape['window_length'], shape['k'], definition['kernel'])
        encoder, retained, cleared = build_joint_encoder(spec)
        lifecycle = build_joint_lifecycle(program)
    else:
        spec = _memory_spec(definition['schema'])
        with optimization_context(VARIANTS['combined_envelope_relative']):
            program = _construct(spec, definition['method'], operation, shape['window_length'], shape['k'])
            program.circuit.gates = cancel_in_envelope(program.circuit, _outputs(program))
        encoder, retained, cleared = build_encoder(program.spec)
        lifecycle = build_lifecycle(program)
    return program, encoder, retained, lifecycle


def validate(group, program, encoder, retained, lifecycle):
    from nativeqknn.adaptive_campaign_checks import joint_pack_independent
    from nativeqknn.correctness import _flatten, _remap_witness, _schema, assert_basis_batch
    from nativeqknn.correctness_reference import exact_knn, packed_memory, raw_memory, read_word, write_word
    from nativeqknn.ir import Circuit
    from nativeqknn.unified_encoding_pilot import JointPrefixPairSpec

    def pack(values):
        if isinstance(program.spec, JointPrefixPairSpec):
            return joint_pack_independent(program.spec, values)
        return packed_memory(_schema(program.spec), values)

    counts = Counter()
    inverse = Circuit()
    inverse.alloc(encoder.n_qubits)
    inverse.extend(reversed(encoder.gates))
    regs = program.registers
    for values in group['datasets']:
        raw = raw_memory(values, program.spec.w)
        encoded = write_word(0, retained, pack(values))
        assert_basis_batch(encoder, [(raw, encoded, {})])
        assert_basis_batch(inverse, [(encoded, raw, {})])
        counts.update(encoder_basis_inputs=1, encoder_inverse_inputs=1)
    outputs = tuple(q for name, registers in regs.items() if name.startswith('output') for q in _flatten(registers))

    def witnesses():
        for values in group['datasets']:
            memory = write_word(0, regs['memory'], pack(values))
            items = range(1 << len(regs['address'])) if program.operation == 'point' else group['queries']
            for item in items:
                initial = memory
                if program.operation == 'point':
                    initial = write_word(initial, regs['address'], item)
                    answer = values[item] % (1 << program.spec.w) if item < len(values) else 0
                else:
                    for word, value in zip(regs['query'], item):
                        initial = write_word(initial, word, value % (1 << program.spec.w))
                    answer = exact_knn(values, item, group['native_shape']['k'])
                patterns = (0, (1 << len(outputs)) - 1,
                            sum((bit % 2) << bit for bit in range(len(outputs))))
                for target in patterns:
                    before = write_word(initial, outputs, target)
                    after = before
                    if program.operation == 'point':
                        after = write_word(after, regs['output'], read_word(before, regs['output']) ^ answer)
                    else:
                        for (distance, identifier), iw, dw in zip(answer, regs['output_ids'], regs['output_distances']):
                            after = write_word(after, iw, read_word(before, iw) ^ identifier)
                            after = write_word(after, dw, read_word(before, dw) ^ distance)
                    yield before, after, {'values': values}

    iterator = iter(witnesses())
    while batch := list(itertools.islice(iterator, 256)):
        assert_basis_batch(program.circuit, batch)
        life_batch = [_remap_witness(lifecycle, program, witness, witness[2]['values']) for witness in batch]
        assert_basis_batch(lifecycle.circuit, life_batch)
        counts.update(query_basis_inputs=len(batch), raw_lifecycle_basis_inputs=len(batch))
    return dict(counts)


def rebuild(workloads, results, output, selected, check_basis):
    from nativeqknn.resource_optimizer_pilot import compiled_metrics
    from nativeqknn.resource_pilot import _outputs

    report = {'status': 'PASS', 'groups': 0, 'profiles': 0, 'operation_rows': 0,
              'basis_validation': check_basis, 'basis_checks': {}, 'compiled_streams_identical': True}
    total = Counter()
    groups = workloads['groups']
    if selected:
        groups = [group for group in groups if group['id'].split('.')[0] in selected or group['id'] in selected]
        if not groups:
            raise ValueError('No selected group exists')
    for group in groups:
        for definition in group['profiles']:
            key = group['id'] + '.' + definition['name']
            for operation in ('point', 'knn'):
                program, encoder, retained, lifecycle = construct(group, definition, operation)
                measured = compiled_metrics(program.circuit, _outputs(program), relative=True)
                expected = results['profiles'][key][operation]
                for name, value in expected['metrics'].items():
                    if measured[name] != value:
                        raise AssertionError(f'{key}/{operation}: {name} differs')
                if (program.spec.storage_qubits != expected['payload_qubits'] or
                        encoder.n_qubits != expected['encoder_metrics']['qubits'] or
                        len(encoder.gates) != expected['encoder_metrics']['clifford_t_gates'] or
                        lifecycle.circuit.n_qubits != expected['lifecycle_metrics']['qubits'] or
                        measured['clifford_t_gates'] + len(encoder.gates) != expected['lifecycle_metrics']['clifford_t_gates']):
                    raise AssertionError(f'{key}/{operation}: encoding or lifecycle differs')
                if check_basis:
                    counts = validate(group, program, encoder, retained, lifecycle)
                    if counts != expected['basis_checks']:
                        raise AssertionError(f'{key}/{operation}: correctness counts differ')
                    total.update(counts)
                report['operation_rows'] += 1
            report['profiles'] += 1
        report['groups'] += 1
        print(f"PASS {group['id']} ({report['profiles']} profiles)", flush=True)
        report['basis_checks'] = dict(total)
        write(output / 'circuit_check.json', report)
    return report


def phases(seed, output):
    from nativeqknn.adaptive_campaign_quantum import run_compiled_checks

    result = run_compiled_checks(seed)
    reports = result['native_query_reports'] + [row[key] for row in result['joint_reports']
                                               for key in ('resident', 'raw_encoder_to_query_lifecycle')]
    if len(reports) != 12 or sum(row['amplitudes_compared'] for row in reports) != 384000:
        raise AssertionError('Compiled phase-check coverage differs')
    write(output / 'phase_check.json', result)
    return {'runs': len(reports), 'amplitudes': sum(row['amplitudes_compared'] for row in reports),
            'maximum_error': max(row['maximum_amplitude_error'] for row in reports)}


def main():
    parser = argparse.ArgumentParser(description='Reproduce exact quantum encoding results and TikZ figures.')
    parser.add_argument('--rebuild', action='store_true', help='Regenerate and compare every selected compiled circuit.')
    parser.add_argument('--validate', action='store_true', help='Also execute basis-state checks on every physical wire.')
    parser.add_argument('--phases', action='store_true', help='Execute the twelve bounded compiled phase checks.')
    parser.add_argument('--group', action='append', help='Select a group ID or its four-digit prefix for rebuilding.')
    parser.add_argument('--output', type=Path, default=ROOT / 'reproduced')
    args = parser.parse_args()
    if (args.validate or args.group) and not args.rebuild:
        parser.error('--validate and --group require --rebuild')
    verify_files()
    workloads = load(ROOT / 'data/workloads.json.gz')
    results = load(ROOT / 'results/reference.json.gz')
    if len(workloads['groups']) != 300 or len(results['profiles']) != 4368:
        raise AssertionError('Incomplete frozen benchmark')
    summary = averages(workloads, results)
    figures = plot_data(workloads, results)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.rebuild:
        summary['circuit_check'] = rebuild(workloads, results, args.output, set(args.group or []), args.validate)
    if args.phases:
        summary['phase_check'] = phases(workloads['seed'], args.output)
    from nativeqknn.plots import export
    export(figures, args.output)
    write(args.output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
