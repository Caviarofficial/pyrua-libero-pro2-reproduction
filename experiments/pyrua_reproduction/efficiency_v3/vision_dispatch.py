"""Bind speculative image features to one exact original segmentation call."""
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter_ns


@dataclass(frozen=True)
class Artifact:
    key: object
    png: bytes


class VisionDispatch:
    def __init__(self, prefetch, source, record, *, primary):
        self.prefetch = prefetch
        self.source = source
        self.record = record
        self.primary = primary
        self.scope = ContextVar('v3_segmentation_scope', default=None)

    def before_forward(self, index):
        if index != 1:
            return
        started = perf_counter_ns()
        try:
            image = self.source(self.primary, -1)
            if image is not None:
                self.prefetch.offer(image.key, image.png)
        except (OSError, ValueError, KeyError, IndexError) as exc:
            self.record({'event': 'prefetch_probe_failed', 'exception_type': type(exc).__name__})
        finally:
            self.record({'event': 'prefetch_probe_cost', 'wall_ns': perf_counter_ns() - started})

    def tool(self, execute, name, args):
        if name != 'segment':
            return execute(name, args)
        token = self.scope.set((args.get('camera') or self.primary, args.get('step', -1)))
        try:
            return execute(name, args)
        finally:
            self.scope.reset(token)

    def segment(self, image, *, fallback, **query):
        scope = self.scope.get()
        if scope is None or scope[0] != self.primary or not isinstance(image, bytes):
            return fallback(image, **query)
        try:
            artifact = self.source(*scope, png=image)
        except (OSError, ValueError, KeyError, IndexError):
            artifact = None
        if artifact is None or not artifact.key.matches(image):
            return fallback(image, **query)
        return self.prefetch.segment(artifact.key, image, **query)
