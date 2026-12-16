"""No-model replay at both the freshness and action-submission boundaries."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .client import LiberoEnv
from .freshness_bridge import FreshnessEnv, StaleActionChunk
from .observation_freshness import ObservationFreshness


class FreshnessReplay(unittest.TestCase):
    def test_single_stream_uses_age_limit(self):
        guard = ObservationFreshness({"pose": 2})
        guard.observe(4, {"pose": 3})
        self.assertEqual(guard.check(5, {"pose": 3}, before_first_action=True).expired, ())
        self.assertEqual(guard.check(6, {"pose": 3}, before_first_action=True).expired, ("pose",))

    def test_async_only_checks_required_stream(self):
        guard = ObservationFreshness({"fast": 1, "slow": 3})
        proposal = {"fast": 3, "slow": 1}
        guard.observe(3, proposal)
        guard.observe(4, {"fast": 4, "unused": 0})
        self.assertEqual(guard.check(4, proposal).expired, ())
        guard.observe(5, {"fast": 5, "unused": 0})
        self.assertEqual(guard.check(5, proposal).expired, ("slow",))

    def test_static_content_does_not_expire_live_source(self):
        guard = ObservationFreshness({"view": 0})
        for now in range(8):
            guard.observe(now, {"view": now})
            self.assertEqual(guard.check(now, {"view": 0}).expired, ())

    def test_frozen_source_and_new_proposal(self):
        guard = ObservationFreshness({"view": 1})
        for now in range(5):
            guard.observe(now, {"view": 0})
        self.assertEqual(guard.check(4, {"view": 0}).expired, ("view",))
        guard.observe(4, {"view": 4})
        self.assertEqual(guard.check(4, {"view": 4}, before_first_action=True).expired, ())
        self.assertEqual(guard.check(4, {"view": 0}, before_first_action=True).expired, ("view",))

    def test_out_of_order_packet_does_not_rewind_live_stream(self):
        guard = ObservationFreshness({"view": 1})
        guard.observe(5, {"view": 5})
        guard.observe(6, {"view": 2})
        self.assertEqual(guard.check(6, {"view": 5}).expired, ())
        self.assertEqual(guard.check(7, {"view": 5}).expired, ("view",))

    def test_missing_or_future_source_is_unknown(self):
        guard = ObservationFreshness({"view": 1})
        guard.observe(5, {"view": 9})
        for proposal in ({}, {"view": 9}, {"view": float("nan")}):
            result = guard.check(5, proposal, before_first_action=True)
            self.assertEqual((result.unknown, result.expired), (("view",), ()))


class ScriptedRemote:
    def __init__(self, capture_stamps, *, terminal_step=None):
        self.next_step_index = 0
        self.captures = capture_stamps
        self.terminal_step = terminal_step
        self.sent = []

    def observation(self):
        stamp = self.captures[self.next_step_index]
        return {key: np.r_[np.zeros(27), stamp, -1]
                for key in ("agentview_calibration_depth", "robot0_eye_in_hand_calibration_depth")}

    def reset(self, **_):
        return self.observation(), {"language_instruction": "fixture"}

    def step(self, action):
        self.sent.append(action.copy())
        self.next_step_index += 1
        terminal = self.next_step_index == self.terminal_step
        return self.observation(), int(terminal), terminal, False, {"success": terminal}


class ActionSubmissionReplay(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(LiberoEnv, "policy_observation", lambda self: {"frame": self.remote.next_step_index})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.actions = np.arange(35, dtype=np.float32).reshape((5, 7))
        self.events = []

    def make_env(self, stamps, terminal=None):
        remote = ScriptedRemote(stamps, terminal_step=terminal)
        env = FreshnessEnv(remote, record=self.events.append)
        obs, _ = env.reset()
        self.assertNotIn("captures", obs)
        env.proposal = self.actions, obs.captures
        return env, remote

    def test_cancels_only_unsent_suffix_with_no_hold_action(self):
        env, remote = self.make_env([0, 0, 0])
        with self.assertRaises(StaleActionChunk) as captured:
            env.chunk_step(self.actions)
        self.assertEqual((captured.exception.result.interruption.submitted_count,
                          captured.exception.result.interruption.discarded_count), (2, 3))
        np.testing.assert_array_equal(remote.sent, self.actions[:2])
        self.assertFalse(env.terminated or env.truncated)
        self.assertIsNone(env.proposal)

    def test_expired_proposal_cancels_before_any_submission(self):
        env, remote = self.make_env([0, 0, 0])
        remote.next_step_index = 2
        with self.assertRaises(StaleActionChunk) as captured:
            env.chunk_step(self.actions)
        self.assertEqual(captured.exception.result.interruption.discarded_count, 5)
        self.assertEqual(remote.sent, [])

    def test_preserves_terminal_receipt_without_checking_future_actions(self):
        env, remote = self.make_env([0, 0, 0], terminal=2)
        _, rewards, term, trunc, _ = env.chunk_step(self.actions)
        self.assertEqual((rewards.tolist(), term.tolist(), trunc.tolist()), ([0, 1], [False, True], [False, False]))
        self.assertEqual(len(remote.sent), 2)
        self.assertTrue(env.success)
        self.assertEqual(self.events, [])

    def test_healthy_chunk_matches_unmodified_env(self):
        stamps = [0, 0, 1, 2, 3, 4]
        env, remote = self.make_env(stamps)
        baseline = LiberoEnv(ScriptedRemote(stamps))
        baseline.reset()
        expected = baseline.chunk_step(self.actions)
        actual = env.chunk_step(self.actions)
        self.assertEqual(actual[0], expected[0])
        for a, b in zip(actual[1:4], expected[1:4]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(actual[4], expected[4])
        np.testing.assert_array_equal(remote.sent, baseline.remote.sent)

    def test_bound_tool_propagates_cancel_and_refreshes_after_partial_submission(self):
        from rpent.tools.toolkit import ToolCancelled

        from .freshness_bridge import FreshnessExecution

        env, remote = self.make_env([0, 0, 0])
        observation = env.policy_observation()
        model = SimpleNamespace(predict=lambda *_: self.actions)
        primitives = SimpleNamespace(_flywheel=None, _recording=True)
        recorded, current = [], []
        primitives.record_frame = lambda obs: recorded.append(obs["frame"])
        primitives.set_obs = lambda obs: current.append(obs["frame"])
        primitives._vlm_chunk = lambda _: env.chunk_step(model.predict(observation))
        FreshnessExecution().attach(env, model, SimpleNamespace(primitives=primitives))
        with self.assertRaisesRegex(ToolCancelled, "Discarded 3 unsent actions"):
            primitives._vlm_chunk("fixture")
        self.assertEqual((recorded, current, len(remote.sent)), ([1, 2], [2], 2))


if __name__ == "__main__":
    unittest.main()
