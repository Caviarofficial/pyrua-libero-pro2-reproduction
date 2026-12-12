"""Read only delivered RGB-D observations; never re-render an old or frozen frame."""
import numpy as np

CAMERAS = {'agentview': 'agentview', 'wrist': 'robot0_eye_in_hand'}


def camera_frame(observation, camera, *, policy=False):
    """Return RGB and depth in the top-first row order used by the camera matrix."""
    name = CAMERAS[camera] + ('_policy' if policy else '')
    rgb = observation[name + '_image']
    depth = observation[name + '_depth']
    packed = observation[name + '_calibration_depth']
    if depth.shape[:2] != rgb.shape[:2] or packed.shape != (29,):
        raise ValueError('Invalid RGB-D packet')
    near, far, frame_step, convention = packed[25:]
    # MuJoCo renders bottom first. Robosuite has already flipped OpenCV (-1)
    # observations; OpenGL (+1) observations still need that conversion.
    if convention == 1:
        rgb, depth = rgb[::-1], depth[::-1]
    elif convention != -1:
        raise ValueError('Unknown image convention')
    return (rgb, depth, {'intrinsic_K': packed[:9].reshape(3, 3),
                         'extrinsic_cam2world': packed[9:25].reshape(4, 4),
                         'depth_near': float(near), 'depth_far': float(far),
                         'frame_step': int(frame_step)})


def back_project(observation, camera, row, col, *, policy=False):
    _, depth, meta = camera_frame(observation, camera, policy=policy)
    if not (0 <= row < depth.shape[0] and 0 <= col < depth.shape[1]):
        raise ValueError('Pixel outside camera image')
    normalized = float(depth[row, col].item())
    near, far = meta['depth_near'], meta['depth_far']
    z = near / (1 - normalized * (1 - near / far))
    ray = np.linalg.solve(meta['intrinsic_K'], np.array([col, row, 1.0]))
    return (meta['extrinsic_cam2world'] @ np.r_[ray * z, 1])[:3]
