from __future__ import annotations
from collections import Counter
import hashlib
import heapq
import json

class Circuit:
    gate_limit = None

    def __init__(self):
        self.gates: list[tuple] = []
        self.n_qubits = 0
        self._available: list[int] = []
        self._live: set[int] = set()
        self.labels: dict[str, list[int]] = {}

    @property
    def qubits(self):
        return self.n_qubits

    def alloc(self, n: int, label: str='') -> tuple[int, ...]:
        if n < 0:
            raise ValueError('negative allocation')
        wires = []
        for _ in range(n):
            if self._available:
                q = heapq.heappop(self._available)
            else:
                q = self.n_qubits
                self.n_qubits += 1
            self._live.add(q)
            wires.append(q)
        if label:
            self.labels[label] = wires.copy()
        return tuple(wires)

    def free(self, wires):
        for q in wires:
            if q not in self._live:
                raise ValueError('double free or unknown wire')
            self._live.remove(q)
            heapq.heappush(self._available, q)

    def _emit(self, op, *wires):
        if len(set(wires)) != len(wires):
            raise ValueError(f'aliased primitive: {op} {wires}')
        if any((q not in self._live for q in wires)):
            raise ValueError('primitive references unallocated wire')
        if self.gate_limit is not None and len(self.gates) >= self.gate_limit:
            raise ResourceLimit('logical gate cap reached during circuit construction')
        self.gates.append((op, *wires))

    def x(self, target):
        self._emit('x', target)

    def cx(self, control, target):
        self._emit('cx', control, target)

    def ccx(self, a, b, target):
        self._emit('ccx', a, b, target)

    def extend(self, gates):
        block = list(gates)
        for (op, *wires) in block:
            if op not in ('x', 'cx', 'ccx') or len(wires) != {'x': 1, 'cx': 2, 'ccx': 3}.get(op) or len(set(wires)) != len(wires):
                raise ValueError('invalid exact primitive')
            if any((q < 0 or q >= self.n_qubits for q in wires)):
                raise ValueError('wire outside circuit')
        if self.gate_limit is not None and len(self.gates) + len(block) > self.gate_limit:
            raise ResourceLimit('logical gate cap reached during circuit construction')
        self.gates.extend(block)

    def inverse_slice(self, start):
        self.extend(reversed(self.gates[start:]))

    def mcx(self, controls, target):
        controls = tuple(controls)
        if len(set(controls + (target,))) != len(controls) + 1:
            raise ValueError('aliased multi-controlled X')
        if not controls:
            self.x(target)
        elif len(controls) == 1:
            self.cx(controls[0], target)
        elif len(controls) == 2:
            self.ccx(*controls, target)
        else:
            scratch = self.alloc(len(controls) - 2, 'mcx_work')
            self.ccx(controls[0], controls[1], scratch[0])
            for j in range(2, len(controls) - 1):
                self.ccx(scratch[j - 2], controls[j], scratch[j - 1])
            self.ccx(scratch[-1], controls[-1], target)
            for j in reversed(range(2, len(controls) - 1)):
                self.ccx(scratch[j - 2], controls[j], scratch[j - 1])
            self.ccx(controls[0], controls[1], scratch[0])
            self.free(scratch)

    def run_basis(self, state: int) -> int:
        if not isinstance(state, int) or state < 0 or state.bit_length() > self.n_qubits:
            raise ValueError('basis state outside register')
        for (op, *q) in self.gates:
            if op == 'x' or (op == 'cx' and state >> q[0] & 1) or (op == 'ccx' and state >> q[0] & 1 and state >> q[1] & 1):
                state ^= 1 << q[-1]
        return state

    def run_sparse(self, amplitudes: dict[int, object]) -> dict[int, object]:
        result = {}
        for (state, amplitude) in amplitudes.items():
            out = self.run_basis(state)
            if out in result:
                raise AssertionError('nonunitary collision')
            result[out] = amplitude
        return result

    def primitive_gates(self):
        for (op, *q) in self.gates:
            if op != 'ccx':
                yield (op, *q)
            else:
                (a, b, t) = q
                yield from [('h', t), ('cx', b, t), ('tdg', t), ('cx', a, t), ('t', t), ('cx', b, t), ('tdg', t), ('cx', a, t), ('t', b), ('t', t), ('h', t), ('cx', a, b), ('t', a), ('tdg', b), ('cx', a, b)]

    def metrics(self):
        counts = Counter((g[0] for g in self.gates))
        clock = [0] * self.n_qubits
        tclock = [0] * self.n_qubits
        primitive_counts = Counter()
        for (op, *wires) in self.primitive_gates():
            primitive_counts[op] += 1
            step = 1 + max((clock[q] for q in wires), default=0)
            tstep = max((tclock[q] for q in wires), default=0) + (op in ('t', 'tdg'))
            for q in wires:
                clock[q] = step
                tclock[q] = tstep
        return {'qubits': self.n_qubits, 'logical_gates': len(self.gates), 'logical_counts': dict(counts), 'clifford_t_gates': sum(primitive_counts.values()), 'clifford_t_counts': dict(primitive_counts), 't_count': primitive_counts['t'] + primitive_counts['tdg'], 'cx_count': primitive_counts['cx'], 'depth': max(clock, default=0), 't_depth_schedule': max(tclock, default=0), 'connectivity': 'all_to_all_logical_no_routing', 'sha256': hashlib.sha256(json.dumps(self.gates).encode()).hexdigest()}

    def qiskit(self, decompose=False):
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(self.n_qubits)
        for (op, *wires) in self.primitive_gates() if decompose else self.gates:
            getattr(qc, op)(*wires)
        return qc

def put(state, wires, value):
    if value < 0 or value >= 1 << len(wires):
        raise ValueError('value does not fit register')
    for (j, q) in enumerate(wires):
        if value >> j & 1:
            state |= 1 << q
        else:
            state &= ~(1 << q)
    return state

def get(state, wires):
    return sum(((state >> q & 1) << j for (j, q) in enumerate(wires)))

def register_mask(*registers):
    return sum((1 << q for q in set((q for reg in registers for q in reg))))

class ResourceLimit(RuntimeError):
    pass
