"""Connect the optional action freshness check to the synchronous sensor packet."""

from dataclasses import asdict

import numpy as np

from .client import LiberoEnv
from .guarded_sequence import guarded_sequence
from .observation_freshness import ObservationFreshness
from .sensor import CAMERAS


def capture_streams(native_policy_inputs):
    suffix = "_policy" if native_policy_inputs else ""
    return tuple(name + suffix + "_calibration_depth" for name in CAMERAS.values())


def new_guard(streams):
    # This interface publishes one sensor packet per simulation tick. The
    # packet stamp is assigned before the observation transform, in that clock.
    return ObservationFreshness(dict.fromkeys(streams, 0))


def capture_clock(next_step):
    return max(0, next_step - 1)


class CapturedObservation(dict):
    """Carry provenance in an attribute, outside the model's input mapping."""

    def __init__(self, observation, captures):
        super().__init__(observation)
        self.captures = captures


class StaleActionChunk(RuntimeError):
    def __init__(self, result):
        self.result = result
        item = result.interruption
        super().__init__(f"{item.reason}. Discarded {item.discarded_count} unsent actions after "
                         f"{item.submitted_count} submitted. Refresh the required observation before planning this action again.")


class FreshnessEnv(LiberoEnv):
    def __init__(self, remote, *, record, **kwargs):
        super().__init__(remote, **kwargs)
        self.record = record
        self.streams = capture_streams(self.native_policy_inputs)
        self.freshness = new_guard(self.streams)
        self.proposal = None

    def policy_observation(self):
        observation = super().policy_observation()
        captures = {}
        for stream in self.streams:
            packet = self.observation.get(stream)
            if packet is not None and packet.shape == (29,):
                captures[stream] = float(packet[27])
        self.freshness.observe(capture_clock(self.remote.next_step_index), captures)
        return CapturedObservation(observation, captures)

    def chunk_step(self, actions, *, return_all_frames=None):
        proposal, self.proposal = self.proposal, None
        if proposal is None or proposal[0] is not actions:
            self.record({"event": "freshness_proposal_unknown", "step": self.remote.next_step_index,
                         "reason": "no_capture_binding"})
            return super().chunk_step(actions, return_all_frames=return_all_frames)

        start = self.remote.next_step_index

        def check(_, __):
            step = self.remote.next_step_index
            evidence = self.freshness.check(capture_clock(step), proposal[1], before_first_action=step == start)
            if step == start and evidence.unknown:
                self.record({"event": "freshness_proposal_unknown", "step": step,
                             "streams": evidence.unknown})
            if evidence.expired:
                return "Required capture expired: " + ", ".join(evidence.expired)
            return None

        result = guarded_sequence(actions, primitive="policy_chunk", observation=None,
                                  step=start, send=self.step, check=check)
        if result.interruption is not None:
            self.record({"event": "freshness_unsent_cancelled", **asdict(result.interruption)})
            raise StaleActionChunk(result)
        if not result.replies:
            raise ValueError("Empty action chunk")
        obs, rewards, term, trunc, info = zip(*result.replies)
        all_frames = self.return_all_frames if return_all_frames is None else return_all_frames
        return (list(obs) if all_frames else obs[-1], np.asarray(rewards), np.asarray(term),
                np.asarray(trunc), list(info))


class FreshnessExecution:
    """Bind the exact input of predict and return a local interruption to RPent."""

    @staticmethod
    def attach(env, model, toolkit):
        from rpent.tools.toolkit import ToolCancelled

        primitives = toolkit.primitives
        if primitives._flywheel is not None:
            raise ValueError("Action freshness is only wired for evaluation")
        predict = model.predict
        run_chunk = primitives._vlm_chunk

        def bound_predict(observation, options=None):
            captures = getattr(observation, "captures", {}).copy()
            env.proposal = None
            actions = predict(observation, options)
            env.proposal = actions, captures
            return actions

        def interruptible_chunk(instruction):
            try:
                return run_chunk(instruction)
            except StaleActionChunk as error:
                for observation, *_ in error.result.replies:
                    if primitives._recording:
                        primitives.record_frame(observation)
                primitives.set_obs(env.policy_observation())
                raise ToolCancelled(str(error)) from None
            finally:
                env.proposal = None

        model.predict = bound_predict
        primitives._vlm_chunk = interruptible_chunk
