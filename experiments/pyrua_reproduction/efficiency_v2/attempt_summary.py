"""Summarize explicit target-bound primitive receipts without asserting grasp state."""
from collections import deque
import json
from copy import deepcopy

class AttemptSummary:
    def __init__(self):
        self.target = None
        self.history = deque(maxlen=3)
        self.revision = -1
        self.sent = set()

    def observe(self, *, target, revision, primitive, parameters, outcome):
        # The caller must resolve the target using public task/command evidence.
        # Ambiguous or multi-target commands invalidate the current history.
        if revision == self.revision:
            return
        if target is None or revision < self.revision:
            self.target = None
            self.history.clear()
            return
        if target != self.target:
            self.history.clear()
        self.target = target
        self.revision = revision
        self.history.append(dict(primitive=primitive, parameters=deepcopy(parameters),
                                 reported_outcome=deepcopy(outcome), revision=revision))

    def feedback(self, *, revision, enabled=True):
        if not enabled or revision != self.revision or len(self.history) < 2:
            return ''
        key = (self.target, revision)
        if key in self.sent:
            return ''
        self.sent.add(key)
        return 'Recent attempts for ' + self.target + ': ' + json.dumps(
            list(self.history), ensure_ascii=False, sort_keys=True
        ) + '. Primitive outcomes are reports. Current object attachment remains to be assessed from observations.'
