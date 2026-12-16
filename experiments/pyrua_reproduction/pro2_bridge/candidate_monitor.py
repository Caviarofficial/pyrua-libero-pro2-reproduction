"""Opt-in observation of grasp phases and stale basket references."""

import re

from .automatic_grasp import AutomaticGrasp
from .placement_tracking import BasketReferenceVerifier, estimate_basket


class CandidateMonitor:
    def __init__(self, segment, record, mode, *, track_empty_stop=False):
        if mode not in {"grasp_shadow", "placement_shadow"}:
            raise ValueError(f"Unsupported candidate monitor mode: {mode}")
        self.grasp = AutomaticGrasp(segment, record, track_empty_stop=track_empty_stop)
        self._segment_service = segment
        self.basket_segment_calls = 0
        self.record = record
        self.mode = mode
        self.reference = None
        self.revision = 0
        self.checked = False
        self.unavailable = False

    def segment(self, image, **prompt):
        self.basket_segment_calls += 1
        return self._segment_service(image, **prompt)

    def _degrade(self, error, step):
        # Shadow checks may lose their service, but must never change actions.
        self.unavailable = True
        self.record({"event": "candidate_monitor_unavailable", "step": step,
                     "exception": type(error).__name__, "detail": str(error)[:240]})

    def before_action(self, obs, action, step):
        if self.unavailable or self.reference is None or action[6] >= 0 or self.checked:
            return
        self.checked = True
        try:
            verification = self.reference(obs, self.revision, step)
        except Exception as error:
            self._degrade(error, step)
            return
        self.record({"event": "placement_shadow_before_open", "step": step,
                     "goal_revision": self.revision, "reference_valid": verification.valid,
                     "reason": verification.reason})

    def after_action(self, obs, action, step, language):
        if self.unavailable:
            return None
        try:
            return self._advance(obs, action, step, language)
        except Exception as error:
            self._degrade(error, step)
            return None

    def _advance(self, obs, action, step, language):
        phase = self.grasp.update(obs, action, step)
        if phase in {"open", "lost", "empty"}:
            self.reference = None
            self.checked = False
        if (self.mode == "placement_shadow" and phase == "held" and self.reference is None
                and re.search(r"\b(?:in|into)\b[^.]*\bbasket\b", language or "", re.I)):
            anchor = estimate_basket(obs, step, self.segment)
            if anchor is not None:
                self.revision += 1
                self.reference = BasketReferenceVerifier(anchor, self.segment, self.record)
                self.record({"event": "placement_shadow_armed", "step": step,
                             "goal_revision": self.revision, "reference_xy": anchor.center_xy})
        return phase


class GraspIntervention(CandidateMonitor):
    """Interrupt carrying after an affirmatively failed target check."""

    def __init__(self, segment, record):
        super().__init__(segment, record, "grasp_shadow", track_empty_stop=True)
        self.block_transport = False
        self.primitive = None

    def before_action(self, obs, action, step):
        if (self.block_transport and action[6] > 0 and self.primitive not in {
                "pi0_pick", "set_gripper"} and (action[:6] != 0).any()):
            from .action_barrier import CandidateActionBlocked

            self.record({"event": "candidate_withheld_action", "step": step,
                         "primitive": self.primitive, "reason": "transport_after_failed_grasp"})
            raise CandidateActionBlocked(
                "Transport withheld: visible target was not retained. "
                "Obtain a new observation and regrasp before carrying.")
        super().before_action(obs, action, step)

    def after_action(self, obs, action, step, language):
        phase = super().after_action(obs, action, step, language)
        self.update_transport_guard(phase, action)
        return phase

    def update_transport_guard(self, phase, action):
        if phase in {"empty", "lost"}:
            self.block_transport = True
        elif phase == "held" or (phase == "open" and action[6] < 0):
            self.block_transport = False

    def inspect_tool_result(self, name, result, step):
        if name != "pi0_pick" or self.unavailable:
            return result
        cause = self.grasp.phase
        if cause not in {"empty", "lost"}:
            if not self.grasp.at_empty_stop(step):
                return result
            cause = "empty_jaw_stop_after_lift"
        response = result.result
        payload = response.get("log", {}).get("result", response)
        if (response.get("terminated") or response.get("truncated")
                or payload.get("terminated") or payload.get("truncated")):
            return result
        self.block_transport = True
        self.record({"event": "candidate_grasp_endpoint_rejected", "step": step, "reason": cause,
                     "original_success": payload.get("success")})
        if payload.get("success") is not True:
            return result
        payload["candidate_primitive_reported_success"] = True
        payload["success"] = False
        payload["error"] = "Grasp check rejected this pickup; re-localize before transporting."
        diagnostics = payload.get("diagnostics") or {}
        payload["diagnostics"] = {**diagnostics, "candidate_grasp_rejection": cause}
        self.record({"event": "candidate_grasp_result_corrected", "step": step, "phase": cause})
        # Rebuild the ToolResult so its precomputed textual blocks reflect the correction.
        return type(result)(name=result.name, result=response, call_id=result.call_id)


class PlacementIntervention(CandidateMonitor):
    """Withhold stale basket releases until the new opening fits the carried item."""

    def __init__(self, segment, record, *, retain_opening_evidence=False):
        super().__init__(segment, record, "placement_shadow")
        self.primitive = None
        self.stale = False
        self.open_started = None
        self.release_anchor = None
        self.revised_rim = None
        self.retain_opening_evidence = retain_opening_evidence
        self.opening_attempt = None

    def _withhold(self, step, reason, *, advice=None):
        from .action_barrier import CandidateActionBlocked

        self.record({"event": "candidate_withheld_action", "step": step, "primitive": self.primitive,
                     "goal_revision": self.revision, "reason": reason})
        hint = ""
        if self.revised_rim is not None:
            estimated = self.revised_rim[0]
            x, y = estimated["center_xy"]
            hint = f" Latest measured opening center XY=({x:.3f}, {y:.3f}) m, rim Z={estimated['height']:.3f} m."
        if advice is not None:
            hint += f" Keep holding. Next stage: {advice.next_phase}."
            if advice.proposed_eef_xyz is not None:
                xyz = ", ".join(f"{value:.3f}" for value in advice.proposed_eef_xyz)
                hint += f" Verified geometric end-effector target ({xyz}) m. Check clear approach and recheck before opening."
        elif self.retain_opening_evidence and reason in {
            "new opening lacks four-edge depth support", "occluded rim lacks enough live depth support"
        }:
            hint += " Repeating release at this same view will not help. Keep holding and expose the basket to the fixed camera before retrying."
        raise CandidateActionBlocked(
            f"Placement withheld: {reason}.{hint} Reobserve the basket, then move the held object over its new opening.")

    def before_action(self, obs, action, step):
        if action[6] >= 0:
            return
        if self.stale:
            if self.unavailable:
                self._withhold(step, "stale release cannot be reverified after observation failure")
            self._confirm_revised_placement(obs, step)
            return
        if self.unavailable or self.reference is None:
            return
        try:
            result = self.reference(obs, self.revision, step)
        except Exception as error:
            self._degrade(error, step)
            return
        uncertain_shift = (self.retain_opening_evidence and self.grasp.phase in {"held", "held_unverified"}
                           and result.reason == "changed basket region could not be localized")
        if result.reason == "visible basket moved" or uncertain_shift:
            self.stale = True
            try:
                self.revised_rim = self._refresh_opening(obs, step)
            except Exception as error:
                self._degrade(error, step)
            self._withhold(step, result.reason)

    def _observe_opening(self, obs, step):
        from .container_geometry import infer_rectangular_opening
        from .reprojection_grasp import static_surface_reference
        from .sensor import camera_frame

        rgb, _, meta = camera_frame(obs, "agentview", policy=True)
        if meta["frame_step"] != max(0, step - 1):
            return None
        liner = self.segment(rgb, text_prompt="white cloth inside basket", min_score=.2)
        opening = infer_rectangular_opening(obs, liner.mask) if liner.found else None
        if opening is None:
            return None
        surface = static_surface_reference(obs, liner.mask)
        if surface is None:
            return None
        return opening, surface

    def _refresh_opening(self, obs, step):
        if not self.retain_opening_evidence:
            return self._observe_opening(obs, step)
        if self.opening_attempt is not None and self.opening_attempt[0] == step:
            return self.opening_attempt[1]
        fresh = self._observe_opening(obs, step)
        self.opening_attempt = step, fresh
        if fresh is not None:
            self.revised_rim = fresh
        return fresh

    def _confirm_revised_placement(self, obs, step):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from .placement_observer import assess_release
        from .sensor import camera_frame
        from .reprojection_grasp import static_surface_support

        if self.grasp.phase != "held" or self.grasp.anchor is None:
            self._withhold(step, "current holding is not verified")
        _, _, meta = camera_frame(obs, "agentview", policy=True)
        if meta["frame_step"] != max(0, step - 1):
            self._withhold(step, "no live frame for revised opening")
        fresh = self._refresh_opening(obs, step)
        if fresh is not None:
            opening, surface = fresh
        elif self.revised_rim is not None:
            opening, surface = self.revised_rim
            support = static_surface_support(surface, obs)
            self.record({"event": "candidate_opening_surface_support", "step": step,
                         "goal_revision": self.revision + 1, "support": support})
            if support is None or support < .45:
                self._withhold(step, "occluded rim lacks enough live depth support")
        else:
            self._withhold(step, "new opening lacks four-edge depth support")
        eef = obs["robot0_eef_pos"]
        rotation = Rotation.from_quat(obs["robot0_eef_quat_xyzw"]).as_matrix()
        points = self.grasp.anchor.local @ rotation.T
        lo, hi = np.quantile(points, [.05, .95], axis=0)
        offsets = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]
        clearance = eef[2] + lo[2] - opening["height"]
        evidence = assess_release(opening["contour"], offsets, eef[:2],
            geometry_step=meta["frame_step"], current_source_step=meta["frame_step"],
            max_source_age=0, uncertainty_m=.018,
            descent_error_m=max(0., -clearance, clearance - .035), descent_tolerance_m=.008)
        if evidence.verdict != "aligned":
            advice = None
            if self.retain_opening_evidence:
                from .placement_observer import PlacementTarget, release_recovery

                target = PlacementTarget.from_geometry(opening["contour"], offsets, opening["height"],
                                                       lo[2], eef[2], release_clearance_m=.0175)
                advice = release_recovery(target, eef, holding_confirmed=True,
                                          geometry_step=meta["frame_step"],
                                          current_source_step=meta["frame_step"], max_source_age=0,
                                          uncertainty_m=.018, descent_tolerance_m=.008)
            self._withhold(step, evidence.reason, advice=advice)
        if self.retain_opening_evidence:
            from .placement_tracking import VerifiedOpeningReference

            # The fresh or live-reprojected opening just passed the full geometry
            # check. A second, whole-basket segmentation can be occluded here.
            self.reference = VerifiedOpeningReference(surface, self.record)
        else:
            reference = estimate_basket(obs, step, self.segment)
            if reference is None:
                self._withhold(step, "cannot identify revised basket reference")
            self.reference = BasketReferenceVerifier(reference, self.segment, self.record)
        self.revision += 1
        self.stale = False
        self.revised_rim = None
        self.opening_attempt = None
        self.record({"event": "candidate_replanned", "step": step,
                     "goal_revision": self.revision, "margin_m": evidence.margin_m})

    def after_action(self, obs, action, step, language):
        reference = self.reference
        anchor = self.grasp.anchor
        if action[6] >= 0:
            self.open_started = None
        elif self.open_started is None:
            self.open_started, self.release_anchor = step, anchor
        phase = super().after_action(obs, action, step, language)
        q = obs["robot0_gripper_qpos"]
        aperture = abs(float(q[0] - q[1]))
        if (action[6] < 0 and reference is not None and step - self.open_started < 8
                and aperture < .06):
            self.reference = reference
            # Preserve the surface used to justify the release while the jaw is opening.
            self.grasp.anchor = self.release_anchor
        elif self.reference is None and action[6] < 0:
            self.stale = False
            self.release_anchor = None
            self.revised_rim = None
            self.opening_attempt = None
        return phase

    def inspect_tool_result(self, name, result, step):
        return result


class CombinedIntervention(PlacementIntervention):
    """Use one grasp observer for both guards and monitor synchronized policy views."""

    def __init__(self, segment, record):
        from .sensor_pause import CameraFreezePause

        super().__init__(segment, record, retain_opening_evidence=True)
        self.grasp.track_empty_stop = True
        self.transport = GraspIntervention(segment, record)
        self.transport.grasp = self.grasp
        self.freeze = CameraFreezePause()

    def before_action(self, obs, action, step):
        self.transport.primitive = self.primitive
        self.transport.before_action(obs, action, step)
        super().before_action(obs, action, step)

    def after_action(self, obs, action, step, language):
        from hashlib import sha256

        pair = tuple(sha256(obs[key].tobytes()).digest()
                     for key in ("agentview_policy_image", "robot0_eye_in_hand_policy_image"))
        transition = self.freeze.observe(step, pair, obs["robot0_eef_pos"])
        if transition:
            self.record(dict(event="candidate_camera_freeze_transition", step=step, reason=transition,
                             primitive=self.primitive))
        phase = super().after_action(obs, action, step, language)
        self.transport.update_transport_guard(phase, action)
        return phase

    def inspect_tool_result(self, name, result, step):
        self.transport.unavailable = self.unavailable
        return self.transport.inspect_tool_result(name, result, step)
