"""Independent optional effect-feedback entry point for PyRUA."""

from functools import partial
import os

from pyrualean import play
from pyrualean.hosts import rpent_libero

from .effect_play import boot
from .effect_shadow import EffectFeedback


def feedback_arm(arm_type, feedback):
    class EffectArm(arm_type):
        def __init__(self, robo, *args, **options):
            super().__init__(robo, *args, **options)
            toolkit = getattr(robo._backend, "toolkit", None)
            self.binding = getattr(toolkit, "effect_binding", None)
            if self.binding is not None:
                robo.effect_frame = self.binding.frame
                robo.bind_effect = self.binding.declare

        def execute_tool(self, name, arguments):
            try:
                result = super().execute_tool(name, arguments)
                if feedback is not None and name in {"python", "run_program"}:
                    return feedback.attach_to(result)
                return result
            finally:
                if self.binding is not None:
                    self.binding.clear()

    return EffectArm


def add_binding_prompt(build):
    def wrapped(*args, **kwargs):
        return build(*args, **kwargs) + (
            "\nOptional effect audit for the next primitive in the same Python cell. "
            "Use only when the target and a fixed reference are separately visible in the current "
            "1024 RGB image. Pixels are (column, row) in that image. "
            "Call robo.bind_effect(tool, entity, reference, entity_pixel, reference_pixel, "
            "frame=robo.effect_frame(camera), minimum_m=threshold_in_m, expected_change=True, camera=camera). "
            "Set expected_change=False when the target should stay fixed relative to the reference. "
            "Use optional direction=(x,y,z) in the fixed reference axes when only displacement "
            "along that direction counts, such as (0,0,1) for upward motion. "
            "The binding expires at the end of the cell. Continue to use normal tools if it cannot be created.\n"
        )

    return wrapped


if __name__ == "__main__":
    feedback = EffectFeedback() if os.environ.get("PYRUA_EFFECT_FEEDBACK", "1") == "1" else None
    rpent_libero.boot = partial(
        boot, on_receipt=feedback.record if feedback else None, expose_binding=True,
        continuous_effect=os.environ.get("PYRUA_EFFECT_CONTINUOUS", "0") == "1")
    play.ArmToolkit = feedback_arm(play.ArmToolkit, feedback)
    play.build_prompt = add_binding_prompt(play.build_prompt)
    raise SystemExit(play.main())
