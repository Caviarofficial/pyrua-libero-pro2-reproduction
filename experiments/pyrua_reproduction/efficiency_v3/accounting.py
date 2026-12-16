"""Reconcile admitted requests and actual usage without imputing missing values."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Usage:
    input: int
    cached: int
    output: int

    @classmethod
    def from_receipt(cls, usage):
        values = cls(
            usage['input_tokens'],
            usage['input_tokens_details']['cached_tokens'],
            usage['output_tokens'],
        )
        if not all(type(value) is int and value >= 0 for value in vars(values).values()):
            raise ValueError('Invalid token counts')
        if values.cached > values.input:
            raise ValueError('Cached inputs exceed total inputs')
        return values

    @property
    def microdollars(self):
        return 10 * (self.input - self.cached) + self.cached + 50 * self.output


def reconcile(rows):
    admitted = {}
    by_response = {}
    usage = {}
    for row in rows:
        kind = row['event']
        if kind == 'request_admitted':
            index = row['index']
            if index != len(admitted) + 1:
                raise ValueError('Invalid admission order')
            admitted[index] = row
        elif kind == 'response_completed':
            index = row['index']
            response = row['response_id']
            if not response or index not in admitted:
                raise ValueError('Completion has no valid admission')
            value = Usage.from_receipt(row['usage']) if row.get('usage') else None
            pair = index, value
            if response in by_response and by_response[response] != pair:
                raise ValueError('Conflicting receipts share a response ID')
            if index in usage and usage[index] != response:
                raise ValueError('An admission has multiple responses')
            usage[index] = response
            by_response[response] = pair
    return admitted, {index: by_response[response][1] for index, response in usage.items()}
