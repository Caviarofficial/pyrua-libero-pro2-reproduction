from copy import deepcopy
from dataclasses import replace
import unittest

from .vision import FrameKey, VisionPrefetch
from .vision_dispatch import Artifact, VisionDispatch


class VisionDispatchTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.png = b'fixture rgb png'
        self.key = FrameKey.for_image(self.png, episode='first', source='main/high',
                                      sequence=0, preprocessing='v1', model='fixture',
                                      precision='fixed', calibration='cal0')
        self.artifact = Artifact(self.key, self.png)
        self.cache = VisionPrefetch(
            lambda data: {'encoding': data}, lambda state, **_: state['encoding'],
            self.fallback, self.events.append, resource_available=lambda: True,
            clone_state=deepcopy,
        )
        self.dispatch = VisionDispatch(self.cache, lambda *_, **__: self.artifact,
                                      self.events.append, primary='main')
        self.addCleanup(self.cache.close)

    @staticmethod
    def fallback(image, **query):
        return 'original'

    def consume(self, camera, image, step=-1):
        def original_tool(*_):
            return self.dispatch.segment(image, fallback=self.fallback, text_prompt='target')
        return self.dispatch.tool(original_tool, 'segment', {'camera': camera, 'step': step})

    def test_primary_frame_only_and_no_speculation_after_first_request(self):
        self.dispatch.before_forward(2)
        self.assertIsNone(self.cache.pending)
        self.dispatch.before_forward(1)
        self.cache.pending[1].result(timeout=1)
        self.assertEqual(self.consume('wrist', self.png), 'original')
        self.assertEqual(self.consume('main', b'other PNG'), 'original')
        self.assertEqual(self.consume('main', self.png), self.png)
        self.assertEqual(self.consume('main', self.png), 'original')
        used = [row for row in self.events if row['event'] == 'prefetch_used']
        self.assertEqual(len(used), 1)

    def test_equal_png_still_falls_back_for_new_calibration_or_episode(self):
        self.dispatch.before_forward(1)
        self.cache.pending[1].result(timeout=1)
        for field in ('calibration', 'episode', 'sequence', 'preprocessing'):
            replacement = 1 if field == 'sequence' else 'changed'
            self.artifact = Artifact(replace(self.key, **{field: replacement}), self.png)
            self.assertEqual(self.consume('main', self.png), 'original')
        self.artifact = None
        self.assertEqual(self.consume('main', self.png), 'original')
        self.assertFalse(any(x['event'] == 'prefetch_used' for x in self.events))


if __name__ == '__main__':
    unittest.main()
