"""Episode-scoped planning admission and orderly terminal shutdown."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from threading import Lock


class Phase(Enum):
    RUNNING = auto()
    TERMINAL_LATCHED = auto()
    TOOL_FLUSHED = auto()
    PLANNER_STOPPED = auto()
    HOST_CLOSED = auto()
    RECEIPT_VERIFIED = auto()
    ARCHIVED = auto()
    FAULT = auto()


@dataclass(frozen=True)
class TerminalReceipt:
    episode: str
    session: str
    request: str
    step: int
    terminated: bool
    truncated: bool
    success: bool | None


class TerminalGate:
    def __init__(self, episode, session, limit=40):
        self.episode = episode
        self.session = session
        self.limit = limit
        self.admitted = 0
        self.in_flight = set()
        self.phase = Phase.RUNNING
        self.receipt = None
        self.last_step = -1
        self.lock = Lock()

    def admit(self, index):
        with self.lock:
            if self.phase is not Phase.RUNNING:
                return 'terminal' if self.receipt else 'fault'
            if self.admitted >= self.limit:
                return 'budget'
            if index != self.admitted + 1:
                raise ValueError('Unexpected request sequence')
            self.admitted += 1
            self.in_flight.add(index)
            return 'forward'

    def stream_closed(self, index):
        with self.lock:
            self.in_flight.remove(index)

    def observe(self, receipt, *, expected_request):
        """Consume a task-layer response authenticated and matched by its adapter."""
        if not receipt.request or receipt.request != expected_request:
            return False
        if (receipt.episode, receipt.session) != (self.episode, self.session):
            return False
        with self.lock:
            if receipt.step < self.last_step:
                return False
            if self.receipt is not None:
                if receipt == self.receipt:
                    return False
                self.phase = Phase.FAULT
                return False
            if self.phase is not Phase.RUNNING:
                return False
            self.last_step = receipt.step
            if not (receipt.terminated or receipt.truncated):
                return False
            self.receipt = receipt
            self.phase = Phase.TERMINAL_LATCHED
            return True

    def tool_flushed(self):
        self._advance(Phase.TERMINAL_LATCHED, Phase.TOOL_FLUSHED)

    def planner_stopped(self):
        with self.lock:
            if self.in_flight:
                raise RuntimeError('Planner still has admitted streams')
            self._advance_locked(Phase.TOOL_FLUSHED, Phase.PLANNER_STOPPED)

    def host_closed(self):
        self._advance(Phase.PLANNER_STOPPED, Phase.HOST_CLOSED)

    def verify_receipt(self, official):
        with self.lock:
            if self.phase is not Phase.HOST_CLOSED:
                raise RuntimeError('Host closure must precede verification')
            if official != self.receipt:
                self.phase = Phase.FAULT
                return False
            self.phase = Phase.RECEIPT_VERIFIED
            return True

    def archived(self):
        self._advance(Phase.RECEIPT_VERIFIED, Phase.ARCHIVED)

    def fault(self):
        with self.lock:
            self.phase = Phase.FAULT

    def _advance(self, expected, next_phase):
        with self.lock:
            self._advance_locked(expected, next_phase)

    def _advance_locked(self, expected, next_phase):
        if self.phase is not expected:
            raise RuntimeError(f'Expected {expected.name}, got {self.phase.name}')
        self.phase = next_phase
