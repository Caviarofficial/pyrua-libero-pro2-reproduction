"""Single-slot exact-frame image feature prefetch for isolated encoders."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from threading import Lock
from time import perf_counter_ns, thread_time_ns


@dataclass(frozen=True)
class FrameKey:
    episode: str
    source: str
    sequence: int
    preprocessing: str
    model: str
    precision: str
    calibration: str
    digest: bytes

    @classmethod
    def for_image(cls, image, *, episode, source, sequence, preprocessing, model,
                  precision, calibration):
        return cls(episode, source, sequence, preprocessing, model, precision,
                   calibration, hashlib.sha256(image).digest())

    def matches(self, image):
        return hashlib.sha256(image).digest() == self.digest


class VisionPrefetch:
    def __init__(self, encode_isolated, decode, sync, record, *,
                 resource_available, clone_state):
        """The encoder must run independently of the synchronous backend."""
        self.encode_isolated = encode_isolated
        self.decode = decode
        self.sync = sync
        self.record = record
        self.resource_available = resource_available
        self.clone_state = clone_state
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='image-prefetch')
        self.lock = Lock()
        self.pending = None
        self.closed = False

    def encode(self, key, image):
        wall_start, cpu_start = perf_counter_ns(), thread_time_ns()
        try:
            return self.encode_isolated(image)
        finally:
            self.record({'event': 'prefetch_encode_cost', 'sequence': key.sequence,
                         'wall_ns': perf_counter_ns() - wall_start,
                         'calling_thread_cpu_ns': thread_time_ns() - cpu_start})

    def offer(self, key, image):
        if not isinstance(image, bytes) or not key.matches(image) or not self.resource_available():
            return False
        with self.lock:
            if self.closed:
                return False
            if self.pending is not None:
                previous_key, future = self.pending
                if previous_key == key or not future.done():
                    return False
                self.record({'event': 'prefetch_unused', 'sequence': previous_key.sequence})
            self.record({'event': 'prefetch_started', 'sequence': key.sequence})
            self.pending = key, self.executor.submit(self.encode, key, image)
            return True

    def segment(self, key, image, **query):
        if not isinstance(image, bytes) or not key.matches(image):
            return self.sync(image, **query)
        taken = None
        with self.lock:
            if self.pending is not None and self.pending[0] == key:
                _, future = self.pending
                if future.done():
                    taken = future
                    self.pending = None
        if taken is None:
            return self.sync(image, **query)
        try:
            state = self.clone_state(taken.result())
            started = perf_counter_ns()
            try:
                result = self.decode(state, **query)
            finally:
                self.record({'event': 'prefetch_decode_cost', 'sequence': key.sequence,
                             'wall_ns': perf_counter_ns() - started})
        except Exception as exc:
            self.record({'event': 'prefetch_failed', 'sequence': key.sequence,
                         'exception_type': type(exc).__name__})
            return self.sync(image, **query)
        self.record({'event': 'prefetch_used', 'sequence': key.sequence})
        return result

    def close(self):
        with self.lock:
            self.closed = True
            if self.pending is not None:
                key, future = self.pending
                cancelled = future.cancel()
                self.record({'event': 'prefetch_unused', 'sequence': key.sequence,
                             'reason': 'episode_closed', 'cancelled_before_running': cancelled})
                self.pending = None
        self.executor.shutdown(wait=True, cancel_futures=True)
