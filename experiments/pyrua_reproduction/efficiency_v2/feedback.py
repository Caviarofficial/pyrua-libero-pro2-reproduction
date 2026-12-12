"""Cell-boundary summaries derived from documented primitive call receipts."""
from collections import deque
import json

ALIASES = {
    'alphabet soup': ('alphabet soup', 'blue and yellow soup can'),
    'tomato sauce': ('tomato sauce',),
    'milk carton': ('milk carton',),
    'wine bottle': ('wine bottle',),
    'moka pot': ('moka pot',),
    'salad dressing': ('salad dressing',),
    'black bowl': ('black bowl',),
}

def target_of(prompt):
    matches = [name for name, phrases in ALIASES.items()
               if any(phrase in prompt.lower() for phrase in phrases)]
    return matches[0] if len(matches) == 1 else None

class RecoveryFeedback:
    def __init__(self):
        self.target = None
        self.attempts = deque(maxlen=3)
        self.last_index = -1

    def update(self, records):
        current = False
        for record in records:
            if record['index'] <= self.last_index:
                continue
            self.last_index = record['index']
            tool = record['tool']
            if tool == 'release':
                self.target = None
                self.attempts.clear()
                current = False
            if tool != 'pi0_pick':
                continue
            kwargs = record['kwargs']
            target = target_of(kwargs.get('prompt', ''))
            if target is None or target != self.target:
                self.attempts.clear()
            self.target = target
            if target is None or not record.get('ok', False):
                current = False
                continue
            summary = record['summary']
            self.attempts.append({
                'call': record['index'],
                'instruction': kwargs.get('prompt'),
                'max_chunks': kwargs.get('max_chunks'),
                'lift_thresh': kwargs.get('lift_thresh'),
                'gripper_closed_thresh': kwargs.get('gripper_closed_thresh'),
                'descent_thresh': kwargs.get('descent_thresh'),
                'reported_success': summary.get('success'),
                'chunks_used': summary.get('chunks_used'),
            })
            current = True
        if not current or len(self.attempts) < 2:
            return ''
        return (
            'Recent pi0_pick attempts for ' + self.target + ': '
            + json.dumps(list(self.attempts), ensure_ascii=False, separators=(',', ':'))
            + '. These reports describe primitive stopping criteria. Assess current object attachment from the observations.'
        )
