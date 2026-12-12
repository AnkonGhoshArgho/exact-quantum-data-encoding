from dataclasses import dataclass
from . import cli, correctness
from .ir import Circuit
from .memory import MemorySpec
from .resource_optimizer_pilot import cancel_in_envelope
from .resource_pilot import optimization_context, VARIANTS

@dataclass(frozen=True)
class JointPrefixPairSpec:
    n: int
    w: int
    signed: bool
    residual_bits: int

    def __post_init__(self):
        if any((type(value) is not int for value in (self.n, self.w, self.residual_bits))):
            raise ValueError('plain integer dimensions required')
        if self.n < 1 or not 1 <= self.w <= 64 or type(self.signed) is not bool:
            raise ValueError('positive count, native width1..64 and Boolean signedness required')
        if not 0 <= self.residual_bits <= self.w:
            raise ValueError('residual width outside native word')

    @property
    def storage_qubits(self):
        return self.w - self.residual_bits + (self.n + 1) // 2 * self.residual_bits

    def supports(self, values):
        if not isinstance(values, (tuple, list)) or any((type(value) is not int for value in values)):
            return False
        return MemorySpec('PREFIX', self.n, self.w, self.signed, residual_bits=self.residual_bits).supports(values) and MemorySpec('PAIR', self.n, self.w, self.signed).supports(values)

    def pack(self, values):
        if not self.supports(values):
            raise ValueError('data violate joint prefix/pair promise')
        (r, h, mask) = (self.residual_bits, self.w - self.residual_bits, (1 << self.w) - 1)
        words = [value & mask for value in values]
        result = words[0] >> r
        for (group, word) in enumerate(words[::2]):
            result |= (word & (1 << r) - 1) << h + group * r
        return result

@dataclass
class JointProgram:
    circuit: Circuit
    registers: dict
    spec: JointPrefixPairSpec
    operation: str
    metadata: dict

def build_joint_encoder(spec):
    c = Circuit()
    raw = c.alloc(spec.n * spec.w, 'raw native data')
    r = spec.residual_bits
    for index in range(1, spec.n):
        for bit in range(r, spec.w):
            c.cx(raw[bit], raw[index * spec.w + bit])
    for index in range(0, spec.n - 1, 2):
        for bit in range(r):
            c.cx(raw[index * spec.w + bit], raw[(index + 1) * spec.w + bit])
    packed = tuple((raw[bit] for bit in range(r, spec.w))) + tuple((raw[index * spec.w + bit] for index in range(0, spec.n, 2) for bit in range(r)))
    cleared = tuple((wire for wire in raw if wire not in set(packed)))
    return (c, packed, cleared)

def _map_register(register, mapping):
    if not register or isinstance(register[0], int):
        return tuple((mapping[wire] for wire in register))
    return tuple((_map_register(word, mapping) for word in register))

def build_joint_query(spec, operation, length=1, k=1, kernel='PREFIX_RESIDUAL'):
    if operation not in ('point', 'knn') or kernel not in ('PREFIX', 'PREFIX_RESIDUAL'):
        raise ValueError('unsupported operation or exact kernel')
    prefix = MemorySpec('PREFIX', spec.n, spec.w, spec.signed, residual_bits=spec.residual_bits)
    with optimization_context(VARIANTS['combined']):
        original = cli._construct(prefix, kernel, operation, length, k)
    original_memory = original.registers['memory']
    if original_memory != tuple(range(prefix.storage_qubits)):
        raise AssertionError('unexpected underlying memory layout')
    if any((gate[-1] in set(original_memory) for gate in original.circuit.gates)):
        raise AssertionError('memory-control-only precondition failed')
    (r, h) = (spec.residual_bits, spec.w - spec.residual_bits)
    memory_map = list(range(h)) + [h + index // 2 * r + bit for index in range(spec.n) for bit in range(r)]
    mapping = tuple(memory_map) + tuple(range(spec.storage_qubits, spec.storage_qubits + original.circuit.n_qubits - prefix.storage_qubits))
    c = Circuit()
    c.alloc(spec.storage_qubits + original.circuit.n_qubits - prefix.storage_qubits)
    gates = [(op, *(mapping[wire] for wire in wires)) for (op, *wires) in original.circuit.gates]
    if any((len(gate[1:]) != len(set(gate[1:])) for gate in gates)):
        raise AssertionError('coordinate identification created an aliased primitive')
    c.extend(gates)
    registers = {name: _map_register(register, mapping) for (name, register) in original.registers.items()}
    registers['memory'] = tuple(range(spec.storage_qubits))
    names = ('output',) if operation == 'point' else ('output_ids', 'output_distances')
    outputs = tuple((wire for name in names for wire in correctness._flatten(registers[name])))
    c.gates = cancel_in_envelope(c, outputs)
    return JointProgram(c, registers, spec, operation, original.metadata | {'representation': 'joint_prefix_pair_intersection', 'kernel': kernel, 'storage_qubits': spec.storage_qubits, 'input_family_restricted': True, 'memory_control_only_coordinate_identification': True})

def build_joint_lifecycle(program):
    (c, packed, cleared) = build_joint_encoder(program.spec)
    mapping = dict(zip(program.registers['memory'], packed))
    for (name, register) in program.registers.items():
        if name != 'memory':
            old = correctness._flatten(register)
            mapping.update(zip(old, c.alloc(len(old), name)))
    c.free(cleared)
    for wire in range(program.circuit.n_qubits):
        if wire not in mapping:
            mapping[wire] = c.alloc(1, 'query scratch')[0]
    c.extend(((op, *(mapping[wire] for wire in wires)) for (op, *wires) in program.circuit.gates))
    registers = {name: _map_register(register, mapping) for (name, register) in program.registers.items()}
    return JointProgram(c, registers, program.spec, program.operation, program.metadata | {'raw_input': tuple(range(program.spec.n * program.spec.w)), 'includes_encoder': True})

def check_joint(spec, values, operation, queries=(), length=1, k=1, kernel='PREFIX_RESIDUAL'):
    from .correctness_reference import exact_knn, raw_memory, read_word, write_word
    if not values or any((not spec.supports(record) for record in values)):
        raise ValueError('all records must satisfy both public promises')
    if operation == 'knn':
        from .correctness_reference import native_bounds
        (low, high) = native_bounds(spec.w, spec.signed)
        if not queries or any((len(query) != length or any((type(x) is not int or not low <= x <= high for x in query)) for query in queries)):
            raise ValueError('explicit queries must fit the original native domain and window length')
    program = build_joint_query(spec, operation, length, k, kernel)
    (encoder, packed, _) = build_joint_encoder(spec)
    witnesses = []
    for record in values:
        raw = raw_memory(record, spec.w)
        compact = write_word(0, packed, spec.pack(record))
        correctness.assert_basis_batch(encoder, [(raw, compact, {'record': record})])
        inverse = Circuit()
        inverse.alloc(encoder.n_qubits)
        inverse.extend(reversed(encoder.gates))
        correctness.assert_basis_batch(inverse, [(compact, raw, {'record': record})])
        regs = program.registers
        initial_memory = write_word(0, regs['memory'], spec.pack(record))
        items = range(1 << len(regs.get('address', ()))) if operation == 'point' else queries
        for item in items:
            initial = initial_memory
            if operation == 'point':
                initial = write_word(initial, regs['address'], item)
                answer = record[item] & (1 << spec.w) - 1 if item < spec.n else 0
            else:
                for (word, value) in zip(regs['query'], item):
                    initial = write_word(initial, word, value & (1 << spec.w) - 1)
                answer = exact_knn(record, item, k)
            for pattern in range(3):
                (outputs, target) = correctness._output_targets(program, pattern)
                before = write_word(initial, outputs, target)
                after = before
                if operation == 'point':
                    after = write_word(after, regs['output'], read_word(before, regs['output']) ^ answer)
                else:
                    for ((distance, identifier), id_word, distance_word) in zip(answer, regs['output_ids'], regs['output_distances']):
                        after = write_word(after, id_word, read_word(before, id_word) ^ identifier)
                        after = write_word(after, distance_word, read_word(before, distance_word) ^ distance)
                witnesses.append((before, after, {'record': record, 'query': item, 'pattern': pattern}))
    if not witnesses:
        raise AssertionError('no independent query witnesses')
    lifecycle = build_joint_lifecycle(program)
    for offset in range(0, len(witnesses), 256):
        batch = witnesses[offset:offset + 256]
        correctness.assert_basis_batch(program.circuit, batch)
        life = [correctness._remap_witness(lifecycle, program, witness, witness[2]['record']) for witness in batch]
        correctness.assert_basis_batch(lifecycle.circuit, life)
    sample = [witnesses[0], witnesses[-1]]
    actual = program.circuit.run_sparse({sample[0][0]: 1 + 2j, sample[1][0]: -3 + 1j})
    expected = {sample[0][1]: 1 + 2j, sample[1][1]: -3 + 1j}
    if actual != expected:
        raise AssertionError('joint coherent mapping failed')
    outputs = tuple((wire for name in (('output',) if operation == 'point' else ('output_ids', 'output_distances')) for wire in correctness._flatten(program.registers[name])))
    from .resource_optimizer_pilot import compiled_metrics
    metrics = compiled_metrics(program.circuit, outputs, relative=True)
    return {'status': 'PASS', 'kernel': kernel, 'operation': operation, 'witnesses': len(witnesses), 'storage_qubits': spec.storage_qubits, 'metrics': metrics, 'encoder_gates': len(encoder.gates), 'lifecycle_qubits': lifecycle.circuit.n_qubits, 'lifecycle_clifford_t_gates': metrics['clifford_t_gates'] + len(encoder.gates)}
