from __future__ import annotations
from .ir import Circuit
from .memory import MemorySpec, build_encoder
from .system import Program, build_lifecycle

def raw_coordinate_control(candidate):
    spec = candidate.spec
    if spec.kind not in ('PREFIX', 'PAIR'):
        raise ValueError('raw coordinate control requires PREFIX or PAIR')
    (_, packed, _) = build_encoder(spec)
    c = Circuit()
    memory = c.alloc(spec.n * spec.w, 'raw_memory')
    rest = c.alloc(candidate.circuit.n_qubits - spec.storage_qubits, 'query_inputs_outputs_work')
    mapping = tuple(packed) + rest
    c.extend(((op, *(mapping[q] for q in wires)) for (op, *wires) in candidate.circuit.gates))

    def remap(reg):
        if not reg:
            return ()
        if isinstance(reg[0], int):
            return tuple((mapping[q] for q in reg))
        return tuple((remap(word) for word in reg))
    registers = {name: remap(reg) for (name, reg) in candidate.registers.items()}
    registers['memory'] = memory
    return Program(c, MemorySpec('RAW', spec.n, spec.w, spec.signed), candidate.operation, registers, candidate.metadata | {'control': 'same_arithmetic_raw_coordinate_storage', 'family_spec': spec.schema_json(), 'raw_memory_restored': True})

def raw_reencode_control(candidate):
    result = build_lifecycle(candidate)
    (encoder, _, _) = build_encoder(candidate.spec)
    result.circuit.extend(reversed(encoder.gates))
    raw = MemorySpec('RAW', candidate.spec.n, candidate.spec.w, candidate.spec.signed)
    return Program(result.circuit, raw, candidate.operation, result.registers | {'memory': tuple(range(raw.storage_qubits))}, result.metadata | {'control': 'same_arithmetic_raw_encode_query_decode', 'family_spec': candidate.spec.schema_json(), 'raw_memory_restored': True, 'query_includes_encoder_and_decoder': True})
