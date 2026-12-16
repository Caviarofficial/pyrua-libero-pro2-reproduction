"""Accept terminal receipts from an explicitly identified task controller."""
from dataclasses import dataclass

from .terminal import TerminalReceipt


@dataclass(frozen=True)
class TaskEvent:
    source: str
    scope: str
    episode: str
    session: str
    request: str
    step: int
    terminal: bool
    truncated: bool = False
    success: bool | None = None


class TaskEventAdapter:
    def __init__(self, closure, *, authority):
        self.closure = closure
        self.authority = authority

    def observe(self, event, *, expected_request):
        if (event.source != self.authority or event.scope != 'task'
                or not (event.terminal or event.truncated)):
            return False
        if event.success is True and not event.terminal:
            return False
        return self.closure.observation(TerminalReceipt(
            event.episode, event.session, event.request, event.step,
            event.terminal, event.truncated, event.success,
        ), expected_request=expected_request)
