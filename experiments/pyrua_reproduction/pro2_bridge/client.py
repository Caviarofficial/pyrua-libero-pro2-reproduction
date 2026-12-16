"""Environment facade for the frozen RPent LIBERO primitives."""
import numpy as np

from .sensor import CAMERAS, camera_frame

ALIASES = {'agentview': 'agentview', 'wrist': 'wrist', 'robot0_eye_in_hand': 'wrist'}


class LiberoEnv:
    def __init__(self, remote, *, native_policy_inputs=False, prefix_actions=(), action_barrier=None, candidate_monitor=None, **spec):
        self.remote, self.spec = remote, spec
        self.native_policy_inputs = native_policy_inputs
        self.prefix_actions = prefix_actions
        self.action_barrier = action_barrier
        self.candidate_monitor = candidate_monitor
        self.prefix_frames = []
        self.return_all_frames = True
        self.observation = None
        self.terminated = self.truncated = self.success = False

    def reset(self):
        if self.observation is not None:
            raise RuntimeError('Use a new session for a new episode')
        self.observation, info = self.remote.reset(**self.spec)
        self.language = info['language_instruction']
        for action in self.prefix_actions:
            sample, _, terminated, truncated, _ = self.step(action)
            if terminated or truncated:
                raise RuntimeError('Official episode ended within the shared prefix')
            self.prefix_frames.append(sample['main_images'])
        return self.policy_observation(), {}

    def step(self, action):
        if self.terminated or self.truncated:
            raise RuntimeError('Official episode is already over')
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Expected a finite seven-dimensional action')
        if self.candidate_monitor is not None:
            self.candidate_monitor.before_action(self.observation, action, self.remote.next_step_index)
        if self.action_barrier is not None:
            self.action_barrier.check(self.observation, action, self.remote.next_step_index)
        self.observation, reward, self.terminated, self.truncated, info = self.remote.step(action)
        if action[6] != 0:
            self._last_gripper = float(action[6])
        self.success = bool(info['success'])
        self.language = info.get('language_instruction', self.language)
        if self.candidate_monitor is not None and not (self.terminated or self.truncated):
            self.candidate_monitor.after_action(self.observation, action, self.remote.next_step_index,
                                                self.language)
        return self.policy_observation(), reward, self.terminated, self.truncated, {}

    def chunk_step(self, actions, *, return_all_frames=None):
        results = []
        monitor = self.candidate_monitor
        freeze = getattr(monitor, "freeze", None)
        for index, action in enumerate(actions):
            if freeze is not None and freeze.paused:
                results.extend(self._hold_frozen_vla(monitor, len(actions) - index))
                break
            results.append(self.step(action))
            if self.terminated or self.truncated:
                break
            if freeze is not None and freeze.paused:
                results.extend(self._hold_frozen_vla(monitor, len(actions) - index - 1))
                break
        if not results:
            raise ValueError('Empty action chunk')
        obs, rewards, term, trunc, info = zip(*results)
        if return_all_frames is None:
            return_all_frames = self.return_all_frames
        return (list(obs) if return_all_frames else obs[-1],
                np.asarray(rewards), np.asarray(term), np.asarray(trunc), list(info))

    def _hold_frozen_vla(self, monitor, discarded):
        from .action_barrier import CandidateActionBlocked

        if not hasattr(self, "_last_gripper"):
            raise CandidateActionBlocked("Frozen dual views before any safe hold command.")
        # Preserve the last jaw command and never resume the old VLA chunk.
        hold = [0., 0., 0., 0., 0., 0., self._last_gripper]
        start = self.remote.next_step_index
        results = []
        for _ in range(24):
            results.append(self.step(hold))
            if self.terminated or self.truncated or not monitor.freeze.paused:
                break
        monitor.record(dict(event="candidate_vla_chunk_discarded", step=start, discarded=discarded,
                            hold_steps=self.remote.next_step_index-start,
                            both_views_recovered=not monitor.freeze.paused))
        return results

    def policy_observation(self):
        obs = self.observation
        quat = np.asarray(obs['robot0_eef_quat_xyzw'])
        if quat.shape != (4,) or not np.isfinite(quat).all() or not np.any(quat):
            raise ValueError('Expected a finite nonzero xyzw quaternion')
        if self.native_policy_inputs:
            from rlinf.envs.libero.utils import quat2axisangle

            rotation = quat2axisangle(quat.copy())
            image_suffix = '_policy_image'
            if any(obs[camera + image_suffix].shape != (256, 256, 3) for camera in CAMERAS.values()):
                raise ValueError('Expected both native 256x256 policy views')
        else:
            quat = quat.astype(np.float64)
            quat /= np.linalg.norm(quat)
            if quat[3] < 0:
                quat = -quat
            sine = np.linalg.norm(quat[:3])
            rotation = quat[:3] * (2 * np.arctan2(sine, quat[3]) / sine) if sine > 1e-8 else np.zeros(3)
            image_suffix = '_image'
        state = np.r_[obs['robot0_eef_pos'], rotation, obs['robot0_gripper_qpos']]
        return {
            'main_images': np.ascontiguousarray(obs['agentview' + image_suffix][::-1, ::-1]),
            'wrist_images': np.ascontiguousarray(obs['robot0_eye_in_hand' + image_suffix][::-1, ::-1]),
            'extra_view_images': None,
            'states': state.astype(np.float32),
            'task_descriptions': self.language,
        }

    def _camera(self, camera, height, width):
        use_native_low = self.native_policy_inputs and (height, width) == (256, 256)
        rgb, depth, meta = camera_frame(self.observation, ALIASES[camera], policy=use_native_low)
        h, w = rgb.shape[:2]
        if h % height or w % width:
            raise ValueError('Requested size must divide delivered camera resolution')
        sy, sx = h // height, w // width
        meta['intrinsic_K'] = (np.diag([1/sx, 1/sy, 1]) @ meta['intrinsic_K']).tolist()
        meta['extrinsic_cam2world'] = meta['extrinsic_cam2world'].tolist()
        # The frozen server exposes MuJoCo's bottom-first render. RPent flips
        # it back exactly once before pairing the raster with the camera matrix.
        return rgb[::sy, ::sx][::-1].copy(), depth[::sy, ::sx][::-1].copy(), meta

    def get_camera_meta(self, camera_name='agentview', height=256, width=256):
        return self._camera(camera_name, height, width)[2]

    def render_camera(self, camera_name='agentview', height=1024, width=1024, depth=False):
        rgb, distance, _ = self._camera(camera_name, height, width)
        return (rgb, distance) if depth else rgb

    def raw_obs(self):
        obs = self.observation
        raw = {key: obs[key] for key in ('robot0_eef_pos', 'robot0_gripper_qpos')}
        raw['robot0_eef_quat'] = obs['robot0_eef_quat_xyzw']
        for camera in CAMERAS.values():
            rgb, depth, _ = self._camera(camera, 256, 256)
            raw[camera + '_image'], raw[camera + '_depth'] = rgb, depth
        return raw

    def get_task_language(self):
        return self.language

    def close(self):
        self.remote.close_transport()
