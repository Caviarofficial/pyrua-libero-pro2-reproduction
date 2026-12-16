"""Coordinate the terminal gate, tool delivery, and the owned planner process."""
from collections.abc import Mapping
import signal
import subprocess
from threading import Condition

from .terminal import Phase, TerminalGate, TerminalReceipt


class EpisodeClosure:
    def __init__(self, episode, session, record, *, limit=40, cost=None):
        self.gate = TerminalGate(episode, session, limit)
        self.cost = cost
        self.record = record
        self.changed = Condition()
        self.pending = 0
        self.transport_errors = []
        self.active_tools = set()
        self.waiting_tools = 0
        self.retiring = False
        self.terminal_tool = None

    def admission(self):
        with self.changed:
            if self.gate.phase is Phase.RUNNING and self.cost is not None and not self.cost.can_admit():
                self.record({'event': 'cost_admission_denied', 'known_microdollars': self.cost.known,
                             'unknown_receipts': len(self.cost.unknown), 'invalid_ceiling': self.cost.invalid})
                return 'cost_budget'
            index = self.gate.admitted + 1
            decision = self.gate.admit(index)
            if decision == 'forward':
                if self.cost is not None:
                    self.cost.admit(index)
                return index
            if decision == 'terminal':
                self.pending += 1
                self.record({'event': 'post_terminal_request', 'count': self.pending})
                self.changed.notify_all()
            return decision

    def transport_finished(self, index, *, ok, usage=None):
        with self.changed:
            self.gate.stream_closed(index)
            if self.cost is not None:
                self.cost.settle(index, usage)
                if self.cost.invalid:
                    self.record({'event': 'cost_ceiling_exceeded', 'index': index})
            if not ok:
                self.transport_errors.append(index)
                if self.gate.receipt is not None:
                    self.gate.fault()
            self.changed.notify_all()

    def observation(self, receipt, *, expected_request):
        with self.changed:
            latched = self.gate.observe(receipt, expected_request=expected_request)
            if latched:
                if len(self.active_tools) == 1:
                    self.terminal_tool = next(iter(self.active_tools))
                else:
                    self.gate.fault()
                    self.record({'event': 'terminal_tool_ambiguous'})
                self.record({'event': 'terminal_latched', 'step': receipt.step,
                             'success': receipt.success, 'request_id': receipt.request})
            self.changed.notify_all()
            return latched

    def tool_waiting(self):
        with self.changed:
            if self.retiring:
                return False
            self.waiting_tools += 1
            return True

    def tool_unqueued(self):
        with self.changed:
            self.waiting_tools -= 1
            self.changed.notify_all()

    def ready_to_stop(self):
        """Caller holds the episode condition lock."""
        return (self.gate.phase is Phase.TOOL_FLUSHED and self.pending > 0
                and not self.gate.in_flight and not self.active_tools and not self.waiting_tools)

    def tool_started(self):
        token = object()
        with self.changed:
            if self.gate.phase is not Phase.RUNNING:
                return None
            self.active_tools.add(token)
        return token

    def tool_finished(self, token, request_id, *, delivered):
        with self.changed:
            self.active_tools.remove(token)
            if self.gate.phase is Phase.TERMINAL_LATCHED and token is self.terminal_tool:
                if not delivered:
                    self.gate.fault()
                    self.changed.notify_all()
                    return
                self.gate.tool_flushed()
                self.record({'event': 'tool_flushed', 'rpc_id': request_id})
            self.changed.notify_all()

    def wait_and_stop(self, process: subprocess.Popen, timeout):
        """Use a held subsequent POST to establish the planner consumed its tool response."""
        with self.changed:
            ready = self.changed.wait_for(
                lambda: self.gate.phase is Phase.FAULT
                or self.ready_to_stop(),
                timeout,
            )
            if not ready or self.gate.phase is Phase.FAULT:
                self.gate.fault()
                self.changed.notify_all()
                raise RuntimeError('Terminal close handshake failed')
            self.retiring = True
        # This handle must refer to the dedicated owned planner. Host services
        # retain their own lifetime, including official result and safe cleanup.
        if process.poll() is None:
            process.terminate()
        try:
            code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.fault()
            raise
        with self.changed:
            if self.gate.phase is Phase.FAULT or code not in (0, -signal.SIGTERM):
                self.gate.fault()
                self.changed.notify_all()
                raise RuntimeError(f'Unexpected planner exit {code}')
            self.gate.planner_stopped()
            self.record({'event': 'planner_stopped', 'returncode': code})
            self.changed.notify_all()
        return code

    def wait_for_disconnect(self, timeout):
        """Hold terminal POSTs while the planner exits. Never synthesize SSE."""
        with self.changed:
            if not self.changed.wait_for(
                lambda: self.gate.phase in {
                    Phase.PLANNER_STOPPED, Phase.HOST_CLOSED, Phase.RECEIPT_VERIFIED,
                    Phase.ARCHIVED, Phase.FAULT,
                }, timeout,
            ):
                self.gate.fault()
                self.changed.notify_all()

    def finish(self, close_host, archive):
        """Persist the real official closure and mark verified only after archive success."""
        try:
            reply = close_host()
            if not isinstance(reply, Mapping):
                raise ValueError('No official outcome receipt')
            official = TerminalReceipt(
                reply['episode_id'], reply['session_id'], reply['last_request_id'],
                reply['step_count'], reply['terminated'], reply['truncated'], reply['success'],
            )
            self.gate.host_closed()
            if not self.gate.verify_receipt(official):
                raise ValueError('Official receipt differs from terminal observation')
            archive(reply)
            self.gate.archived()
            self.record({'event': 'runtime_closed', 'close_origin': 'runtime_terminal'})
        except Exception:
            self.fault()
            raise

    def fault(self):
        with self.changed:
            self.gate.fault()
            self.changed.notify_all()
