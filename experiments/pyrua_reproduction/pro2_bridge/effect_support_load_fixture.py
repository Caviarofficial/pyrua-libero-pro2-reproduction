"""Generate an emulated aggregate load-cell stream in a controlled physics fixture."""

import argparse
import json
from pathlib import Path

import numpy as np

from .effect_placement_dwell_fixture import field
from .environment import DualResolutionAdapter


class LoadTrace:
    """Publish aggregate force, never target pose, contact identities or task truth."""

    def __init__(self, adapter, support):
        self.adapter = adapter
        self.support = support
        self.rows = []

    def prepare(self, sim):
        fixture = self.adapter._env.env.objects_dict[self.support]
        self.geoms = {sim.model.geom_name2id(name) for name in fixture.contact_geoms}
        self.tare_n = self.downward_load(sim)

    def downward_load(self, sim):
        import mujoco

        force = np.zeros(6)
        net = 0.0
        model, data = sim.model._model, sim.data._data
        for index in range(data.ncon):
            contact = data.contact[index]
            one, two = contact.geom1 in self.geoms, contact.geom2 in self.geoms
            if one == two:
                continue
            external = contact.geom2 if one else contact.geom1
            # Exclude the mounting/contact surface. The proxy reads applied
            # load on the basket, not the opposing reaction of the floor.
            if model.body_weldid[model.geom_bodyid[external]] == 0:
                continue
            mujoco.mj_contactForce(model, data, index, force)
            world_z = np.asarray(contact.frame).reshape(3, 3)[:, 2] @ force[:3]
            net += world_z if one else -world_z
        return float(net)

    def __call__(self, sim, step):
        self.rows.append(
            dict(
                source_step=step,
                support=self.support,
                force_n=self.downward_load(sim),
                tare_n=self.tare_n,
            )
        )


class EqualMassDecoyTrace(LoadTrace):
    """Fixture-only intervention: place a decoy with the surveyed target mass."""

    def __init__(self, adapter, support, decoy, mass_kg):
        super().__init__(adapter, support)
        self.decoy = decoy
        self.mass_kg = mass_kg

    def prepare(self, sim):
        super().prepare(sim)
        env = self.adapter._env.env
        model = sim.model._model
        body_id = env.obj_body_id[self.decoy]
        model.body_inertia[body_id] *= self.mass_kg / model.body_mass[body_id]
        model.body_mass[body_id] = self.mass_kg
        support = sim.data.get_joint_qpos(env.objects_dict[self.support].joints[0])
        joint = env.objects_dict[self.decoy].joints[0]
        pose = sim.data.get_joint_qpos(joint).copy()
        pose[:3] = support[:3] + [0.0, 0.0, 0.18]
        sim.data.set_joint_qpos(joint, pose)
        sim.data.set_joint_qvel(joint, np.zeros(6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("judge_check", type=Path)
    parser.add_argument("--decoy-output", type=Path)
    args = parser.parse_args()
    standards = json.loads(args.judge_check.read_text())
    measurements = {}
    decoys = {}
    for task, target in ((2, "salad_dressing_1"), (4, "ketchup_1")):
        adapter = DualResolutionAdapter()
        try:
            adapter.create(
                dict(
                    suite="libero_object",
                    task_id=task,
                    variant="BASE",
                    seed=156,
                    init_state_id=0,
                    control_mode="relative",
                    camera_height=1024,
                    camera_width=1024,
                    max_steps=280,
                    camera_names=["agentview", "robot0_eye_in_hand"],
                )
            )
            env = adapter._env.env
            model = env.sim.model._model
            mass_kg = float(model.body_mass[env.obj_body_id[target]])
            expected_n = mass_kg * float(np.linalg.norm(model.opt.gravity))
            for standard in (row for row in standards if row["task"] == task):
                instrument = LoadTrace(adapter, "basket_1")
                rows, moved = field(
                    adapter,
                    target,
                    "basket_1",
                    standard["offset_m"],
                    standard["known_horizontal_velocity_m_s"],
                    standard["init"],
                    standard["seed"],
                    relocate_after=1
                    if standard["relocation_step"] is not None
                    else None,
                    capture=instrument,
                )
                assert (
                    standard["samples"] == rows and standard["relocation_step"] == moved
                )
                key = f"{task}-{standard['case']}"
                measurements[key] = dict(expected_n=expected_n, samples=instrument.rows)
                print(
                    key,
                    round(expected_n, 4),
                    [round(x["force_n"], 4) for x in instrument.rows[:9]],
                    round(instrument.rows[-1]["force_n"], 4),
                    flush=True,
                )
            if args.decoy_output is not None:
                decoy = EqualMassDecoyTrace(
                    adapter, "basket_1", "cream_cheese_1", mass_kg
                )
                labels, _ = field(
                    adapter, target, "basket_1", 0.24, 0.0, 0, 156, capture=decoy
                )
                assert not any(row["success"] for row in labels)
                decoys[str(task)] = dict(
                    expected_n=expected_n,
                    samples=decoy.rows,
                    requested_target_never_placed=True,
                )
                print(task, "decoy load", decoy.rows[-1]["force_n"], flush=True)
        finally:
            adapter.close()
    args.output.write_text(json.dumps(measurements, indent=2) + "\n")
    if args.decoy_output is not None:
        args.decoy_output.write_text(json.dumps(decoys, indent=2) + "\n")


if __name__ == "__main__":
    main()
