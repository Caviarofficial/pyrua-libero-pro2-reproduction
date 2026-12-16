"""Read simulator motion for post-run diagnostics without changing observations."""


def add_motion_evidence(env, reply):
    gripper = env.robots[0].gripper
    data = env.sim.data
    objects = {}
    for name, obj in env.objects_dict.items():
        body = env.obj_body_id[name]
        objects[name] = {
            'xyz': data.body_xpos[body].tolist(),
            'quat_wxyz': data.body_xquat[body].tolist(),
            'bilateral_gripper_contact': bool(env._check_grasp(gripper, obj.contact_geoms)),
        }
    audit = reply['sensor_audit']
    reply['sensor_audit'] = {
        **audit,
        'motion': {
            'objects': objects,
            'gripper_qpos': reply['observation']['robot0_gripper_qpos'].tolist(),
        },
    }
    return reply
