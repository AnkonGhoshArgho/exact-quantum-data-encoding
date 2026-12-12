from __future__ import annotations
from dataclasses import dataclass
import json
import operator
from typing import Callable, Sequence
from .ir import Circuit
_GF2_KINDS = frozenset({'GF2_ADDRESS_AFFINE', 'GF2_PIVOT'})

def _integer(value: object, label: str) -> int:
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{label} must be an integer') from exc

@dataclass(frozen=True)
class MemorySpec:
    kind: str
    n: int
    w: int
    signed: bool = True
    exceptions: tuple[int, ...] = ()
    residual_bits: int | None = None

    def __post_init__(self) -> None:
        kind = str(self.kind).upper()
        if kind not in {'RAW', 'PREFIX', 'PAIR', *_GF2_KINDS}:
            raise ValueError(f'unsupported memory kind: {self.kind}')
        (n, w) = (_integer(self.n, 'n'), _integer(self.w, 'w'))
        if n < 1 or w < 1:
            raise ValueError('n and w must be positive')
        if not isinstance(self.signed, bool):
            raise ValueError('signed must be a bool')
        exceptions = tuple((_integer(i, 'exception address') for i in self.exceptions))
        if len(set(exceptions)) != len(exceptions):
            raise ValueError('exception addresses must be distinct')
        exceptions = tuple(sorted(exceptions))
        object.__setattr__(self, 'kind', kind)
        object.__setattr__(self, 'n', n)
        object.__setattr__(self, 'w', w)
        object.__setattr__(self, 'exceptions', exceptions)
        if kind == 'PREFIX':
            if self.residual_bits is None:
                raise ValueError('PREFIX requires public residual_bits')
            r = _integer(self.residual_bits, 'residual_bits')
            if not 0 <= r <= w:
                raise ValueError('residual_bits must lie between zero and w')
            if exceptions:
                raise ValueError('PREFIX does not use exception addresses')
            object.__setattr__(self, 'residual_bits', r)
        elif self.residual_bits is not None:
            raise ValueError('residual_bits applies only to PREFIX')
        if kind in _GF2_KINDS:
            if n & n - 1:
                raise ValueError('GF2 representations require a power-of-two n')
            pivots = set(self.pivots)
            if any((i < 0 or i >= n or i in pivots for i in exceptions)):
                raise ValueError('GF2 exceptions must be valid nonpivot addresses')
        elif exceptions:
            raise ValueError('exceptions apply only to GF2 representations')

    @property
    def address_bits(self) -> int:
        return (self.n - 1).bit_length()

    @property
    def prefix_bits(self) -> int:
        return self.w - int(self.residual_bits) if self.kind == 'PREFIX' else 0

    @property
    def pivots(self) -> tuple[int, ...]:
        return (0,) + tuple((1 << j for j in range(self.address_bits)))

    @property
    def storage_qubits(self) -> int:
        if self.kind == 'RAW':
            return self.n * self.w
        if self.kind == 'PAIR':
            return (self.n + 1) // 2 * self.w
        if self.kind == 'PREFIX':
            return self.prefix_bits + self.n * int(self.residual_bits)
        return (len(self.pivots) + len(self.exceptions)) * self.w

    @property
    def saved_data_qubits(self) -> int:
        return self.n * self.w - self.storage_qubits

    @property
    def schema_classical_bytes(self) -> int:
        return len(json.dumps(self.schema_json(), sort_keys=True, separators=(',', ':')).encode('utf-8'))

    def schema_json(self) -> dict[str, object]:
        result: dict[str, object] = {'kind': self.kind, 'n': self.n, 'w': self.w, 'signed': self.signed, 'address_bits': self.address_bits, 'storage_qubits': self.storage_qubits}
        if self.kind == 'PREFIX':
            result['residual_bits'] = self.residual_bits
        if self.kind == 'PAIR':
            result['representative_count'] = (self.n + 1) // 2
        if self.kind in _GF2_KINDS:
            result['exceptions'] = list(self.exceptions)
            result['model_word_count'] = len(self.pivots)
            result['model_coordinates'] = 'raw_pivots' if self.kind == 'GF2_PIVOT' else 'affine_coefficients'
        return result

    def _words(self, values: Sequence[int]) -> tuple[int, ...]:
        if len(values) != self.n:
            raise ValueError(f'expected {self.n} values')
        lower = -(1 << self.w - 1) if self.signed else 0
        upper = (1 << self.w - 1) - 1 if self.signed else (1 << self.w) - 1
        mask = (1 << self.w) - 1
        result = tuple((_integer(v, 'value') for v in values))
        if any((v < lower or v > upper for v in result)):
            raise ValueError('value outside declared word range')
        return tuple((v & mask for v in result))

    def supports(self, values: Sequence[int]) -> bool:
        try:
            words = self._words(values)
        except (TypeError, ValueError):
            return False
        if self.kind == 'RAW':
            return True
        if self.kind == 'PAIR':
            return all((words[index] == words[index + 1] for index in range(0, self.n - 1, 2)))
        if self.kind == 'PREFIX':
            r = int(self.residual_bits)
            return all((word >> r == words[0] >> r for word in words))
        model = (words[0],) + tuple((words[1 << j] ^ words[0] for j in range(self.address_bits)))
        exempt = set(self.exceptions)
        for (i, word) in enumerate(words):
            predicted = model[0]
            for j in range(self.address_bits):
                if i & 1 << j:
                    predicted ^= model[j + 1]
            if i not in exempt and word != predicted:
                return False
        return True

    def encode_values(self, values: Sequence[int]) -> tuple[int, ...]:
        words = self._words(values)
        if not self.supports(values):
            raise ValueError('values do not satisfy the public memory promise')
        if self.kind == 'RAW':
            return tuple((word >> bit & 1 for word in words for bit in range(self.w)))
        if self.kind == 'PAIR':
            return tuple((words[index] >> bit & 1 for index in range(0, self.n, 2) for bit in range(self.w)))
        if self.kind == 'PREFIX':
            r = int(self.residual_bits)
            return tuple((words[0] >> bit & 1 for bit in range(r, self.w))) + tuple((word >> bit & 1 for word in words for bit in range(r)))
        model = (words[0],) + tuple((words[1 << j] ^ words[0] for j in range(self.address_bits)))
        residuals = []
        for i in self.exceptions:
            predicted = model[0]
            for j in range(self.address_bits):
                if i & 1 << j:
                    predicted ^= model[j + 1]
            residuals.append(words[i] ^ predicted)
        stored_model = tuple((words[i] for i in self.pivots)) if self.kind == 'GF2_PIVOT' else model
        return tuple((word >> bit & 1 for word in (*stored_model, *residuals) for bit in range(self.w)))

    def decode_values(self, encoded: Sequence[int]) -> tuple[int, ...]:
        if len(encoded) != self.storage_qubits:
            raise ValueError('encoded length does not match storage_qubits')
        bits = tuple((_integer(bit, 'encoded bit') for bit in encoded))
        if any((bit not in (0, 1) for bit in bits)):
            raise ValueError('encoded elements must be bits')

        def word_at(start: int, width: int) -> int:
            return sum((bits[start + bit] << bit for bit in range(width)))
        if self.kind == 'RAW':
            words = tuple((word_at(i * self.w, self.w) for i in range(self.n)))
        elif self.kind == 'PAIR':
            words = tuple((word_at(i // 2 * self.w, self.w) for i in range(self.n)))
        elif self.kind == 'PREFIX':
            (r, p) = (int(self.residual_bits), self.prefix_bits)
            prefix = word_at(0, p) << r
            words = tuple((prefix | word_at(p + i * r, r) for i in range(self.n)))
        else:
            model = tuple((word_at(i * self.w, self.w) for i in range(len(self.pivots))))
            if self.kind == 'GF2_PIVOT':
                model = (model[0],) + tuple((word ^ model[0] for word in model[1:]))
            residuals = {i: word_at((len(self.pivots) + k) * self.w, self.w) for (k, i) in enumerate(self.exceptions)}
            expanded = []
            for i in range(self.n):
                value = model[0] ^ residuals.get(i, 0)
                for j in range(self.address_bits):
                    if i & 1 << j:
                        value ^= model[j + 1]
                expanded.append(value)
            words = tuple(expanded)
        if self.signed:
            return tuple((word - (1 << self.w) if word & 1 << self.w - 1 else word for word in words))
        return words

def build_encoder(spec: MemorySpec) -> tuple[Circuit, tuple[int, ...], tuple[int, ...]]:
    circuit = Circuit()
    raw = tuple(circuit.alloc(spec.n * spec.w, label='raw_input'))
    if spec.kind == 'RAW':
        return (circuit, raw, ())
    if spec.kind == 'PAIR':
        packed = tuple((raw[index * spec.w + bit] for index in range(0, spec.n, 2) for bit in range(spec.w)))
        for index in range(0, spec.n - 1, 2):
            for bit in range(spec.w):
                circuit.cx(raw[index * spec.w + bit], raw[(index + 1) * spec.w + bit])
    elif spec.kind == 'PREFIX':
        r = int(spec.residual_bits)
        packed = tuple((raw[bit] for bit in range(r, spec.w))) + tuple((raw[i * spec.w + bit] for i in range(spec.n) for bit in range(r)))
        for i in range(1, spec.n):
            for bit in range(r, spec.w):
                circuit.cx(raw[bit], raw[i * spec.w + bit])
    else:
        pivots = spec.pivots
        if spec.kind == 'GF2_ADDRESS_AFFINE':
            for j in range(spec.address_bits):
                for bit in range(spec.w):
                    circuit.cx(raw[bit], raw[(1 << j) * spec.w + bit])
        pivot_set = set(pivots)
        for i in range(spec.n):
            if i in pivot_set:
                continue
            for bit in range(spec.w):
                target = raw[i * spec.w + bit]
                if spec.kind == 'GF2_ADDRESS_AFFINE' or i.bit_count() % 2 == 0:
                    circuit.cx(raw[bit], target)
                for j in range(spec.address_bits):
                    if i & 1 << j:
                        circuit.cx(raw[(1 << j) * spec.w + bit], target)
        packed = tuple((raw[i * spec.w + bit] for i in (*pivots, *spec.exceptions) for bit in range(spec.w)))
    retained = set(packed)
    cleared = tuple((wire for wire in raw if wire not in retained))
    return (circuit, packed, cleared)

def _validate_io(spec: MemorySpec, memory: Sequence[int], out: Sequence[int], address: Sequence[int]=()) -> None:
    if len(memory) != spec.storage_qubits or len(out) != spec.w:
        raise ValueError('memory/output widths do not match schema')
    all_wires = tuple(memory) + tuple(out) + tuple(address)
    if len(set(all_wires)) != len(all_wires):
        raise ValueError('memory, output, and address wires must be disjoint')

def emit_word_xor(c: Circuit, spec: MemorySpec, memory: Sequence[int], index: int, out: Sequence[int]) -> None:
    _validate_io(spec, memory, out)
    index = _integer(index, 'index')
    if index < 0 or index >= spec.n:
        return
    if spec.kind == 'RAW':
        for bit in range(spec.w):
            c.cx(memory[index * spec.w + bit], out[bit])
    elif spec.kind == 'PAIR':
        for bit in range(spec.w):
            c.cx(memory[index // 2 * spec.w + bit], out[bit])
    elif spec.kind == 'PREFIX':
        (r, p) = (int(spec.residual_bits), spec.prefix_bits)
        for bit in range(p):
            c.cx(memory[bit], out[r + bit])
        for bit in range(r):
            c.cx(memory[p + index * r + bit], out[bit])
    else:
        for bit in range(spec.w):
            if spec.kind == 'GF2_ADDRESS_AFFINE' or index.bit_count() % 2 == 0:
                c.cx(memory[bit], out[bit])
            for j in range(spec.address_bits):
                if index & 1 << j:
                    c.cx(memory[(j + 1) * spec.w + bit], out[bit])
        if index in spec.exceptions:
            start = (len(spec.pivots) + spec.exceptions.index(index)) * spec.w
            for bit in range(spec.w):
                c.cx(memory[start + bit], out[bit])

def _mcx(c: Circuit, controls: Sequence[int], target: int) -> None:
    if not controls:
        c.x(target)
    elif len(controls) == 1:
        c.cx(controls[0], target)
    elif len(controls) == 2:
        c.ccx(controls[0], controls[1], target)
    else:
        c.mcx(tuple(controls), target)

def _equality_body(c: Circuit, address: Sequence[int], index: int, body: Callable[[int | None], None]) -> None:
    negated = tuple((wire for (bit, wire) in enumerate(address) if not index & 1 << bit))
    for wire in negated:
        c.x(wire)
    if not address:
        body(None)
    elif len(address) == 1:
        body(address[0])
    else:
        flag = tuple(c.alloc(1, label='address_equal'))
        _mcx(c, address, flag[0])
        body(flag[0])
        _mcx(c, address, flag[0])
        c.free(flag)
    for wire in reversed(negated):
        c.x(wire)

def _copy_selected(c: Circuit, condition: int | None, sources: Sequence[int], targets: Sequence[int]) -> None:
    for (source, target) in zip(sources, targets):
        if condition is None:
            c.cx(source, target)
        else:
            c.ccx(condition, source, target)

def emit_point_xor(c: Circuit, spec: MemorySpec, memory: Sequence[int], address: Sequence[int], out: Sequence[int]) -> None:
    _validate_io(spec, memory, out, address)
    if len(address) != spec.address_bits:
        raise ValueError('address width does not match schema')
    if spec.kind == 'PAIR':
        for group in range(spec.n // 2):
            sources = memory[group * spec.w:(group + 1) * spec.w]
            _equality_body(c, address[1:], group, lambda flag, sources=sources: _copy_selected(c, flag, sources, out))
        if spec.n % 2:
            sources = memory[spec.n // 2 * spec.w:]
            _equality_body(c, address, spec.n - 1, lambda flag: _copy_selected(c, flag, sources, out))
        return
    if spec.kind in _GF2_KINDS:
        if spec.kind == 'GF2_PIVOT' and address:
            parity = address[0]
            for control in address[1:]:
                c.cx(control, parity)
            c.x(parity)
            for bit in range(spec.w):
                c.ccx(parity, memory[bit], out[bit])
            c.x(parity)
            for control in reversed(address[1:]):
                c.cx(control, parity)
        else:
            for bit in range(spec.w):
                c.cx(memory[bit], out[bit])
        for bit in range(spec.w):
            for (j, control) in enumerate(address):
                c.ccx(control, memory[(j + 1) * spec.w + bit], out[bit])
        for (k, index) in enumerate(spec.exceptions):
            start = (len(spec.pivots) + k) * spec.w
            sources = memory[start:start + spec.w]
            _equality_body(c, address, index, lambda flag, sources=sources: _copy_selected(c, flag, sources, out))
        return
    if spec.kind == 'RAW':
        for index in range(spec.n):
            sources = memory[index * spec.w:(index + 1) * spec.w]
            _equality_body(c, address, index, lambda flag, sources=sources: _copy_selected(c, flag, sources, out))
        return
    (r, p) = (int(spec.residual_bits), spec.prefix_bits)
    if p:
        if spec.n == 1 << spec.address_bits:
            _copy_selected(c, None, memory[:p], out[r:])
        else:
            valid = tuple(c.alloc(1, label='address_valid'))
            for index in range(spec.n):
                _equality_body(c, address, index, lambda flag: _mcx(c, () if flag is None else (flag,), valid[0]))
            _copy_selected(c, valid[0], memory[:p], out[r:])
            for index in reversed(range(spec.n)):
                _equality_body(c, address, index, lambda flag: _mcx(c, () if flag is None else (flag,), valid[0]))
            c.free(valid)
    if r:
        for index in range(spec.n):
            sources = memory[p + index * r:p + (index + 1) * r]
            _equality_body(c, address, index, lambda flag, sources=sources: _copy_selected(c, flag, sources, out[:r]))
