from copy import deepcopy
from dataclasses import replace
from threading import Event
import unittest

from .vision import FrameKey, VisionPrefetch


class PrefetchTests(unittest.TestCase):
    def test_inflight_does_not_delay_sync_or_enqueue_stale_work(self):
        image = b'camera frame'
        key = FrameKey.for_image(image, episode='ep', source='camera', sequence=1,
                                 preprocessing='v1', model='model', precision='fp32',
                                 calibration='cal1')
        start, release = Event(), Event()
        events = []

        def encode(data):
            start.set()
            if not release.wait(3):
                raise RuntimeError('Fixture timed out')
            return {'feature': [data]}

        cache = VisionPrefetch(encode, lambda state, **_: state, lambda *_: 'sync',
                               events.append, resource_available=lambda: True, clone_state=deepcopy)
        try:
            self.assertTrue(cache.offer(key, image))
            self.assertTrue(start.wait(1))
            self.assertEqual(cache.segment(key, image), 'sync')
            self.assertFalse(cache.offer(replace(key, sequence=2), image))
            self.assertEqual(cache.segment(replace(key, calibration='cal2'), image), 'sync')
            self.assertEqual(cache.segment(key, b'new bytes'), 'sync')
            release.set()
            cache.pending[1].result(timeout=1)
            self.assertEqual(cache.segment(key, image), {'feature': [image]})
            self.assertEqual([e['event'] for e in events], [
                'prefetch_started', 'prefetch_encode_cost', 'prefetch_decode_cost', 'prefetch_used'])
        finally:
            release.set()
            cache.close()

    def test_completed_encoding_unused_at_episode_close_is_metered_once(self):
        key = FrameKey.for_image(b'frame', episode='eps', source='camera', sequence=0,
                                 preprocessing='v1', model='model', precision='fp32', calibration='cal')
        events = []
        cache = VisionPrefetch(bytes, lambda state, **_: state, lambda *_: 'sync',
                               events.append, resource_available=lambda: True, clone_state=deepcopy)
        try:
            self.assertTrue(cache.offer(key, b'frame'))
            cache.pending[1].result(timeout=1)
            cache.close()
            cache.close()
            self.assertEqual([e['event'] for e in events], [
                'prefetch_started', 'prefetch_encode_cost', 'prefetch_unused'])
            self.assertFalse(events[-1]['cancelled_before_running'])
        finally:
            cache.close()


if __name__ == '__main__':
    unittest.main()
