"""Local RGB-D extension for the pinned Pro2.0 worker, scoped to verified cases."""
from unittest.mock import patch

import numpy as np
from libero_remote.environment.libero import LiberoEnvironmentAdapter

POLICY_SIZE = 256

SUPPORTED_CASES = {'BASE', 'S15', 'D07', 'D10'}


class RGBDAdapter(LiberoEnvironmentAdapter):
    """Keep the official reset, step and verdict while adding sensor frames."""

    supported_cases = SUPPORTED_CASES

    def create(self, spec):
        from libero.libero import envs

        if spec.get('variant', 'base').upper() not in self.supported_cases:
            raise ValueError('RGB-D semantics not yet qualified for this case')
        original_constructor = envs.OffScreenRenderEnv

        def create_rgbd(**kwargs):
            wrapper = original_constructor(**kwargs, camera_depths=True)
            self.attach_sensor_metadata(wrapper.env, kwargs['camera_names'])
            return wrapper

        # Worker owns exactly one adapter. The temporary patch is local to it.
        with patch.object(envs, 'OffScreenRenderEnv', create_rgbd):
            return super().create(spec)

    @staticmethod
    def camera_calibration(sim, camera, height, width):
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix, get_camera_intrinsic_matrix,
        )

        matrix = get_camera_intrinsic_matrix(sim, camera, height, width)
        pose = get_camera_extrinsic_matrix(sim, camera)
        extent = sim.model.stat.extent
        return np.concatenate((matrix.ravel(), pose.ravel(),
                               [extent * sim.model.vis.map.znear, extent * sim.model.vis.map.zfar]))

    def sensor_fields(self, env, camera, observation, step, convention):
        depth = observation[camera + '_depth']
        calibration = self.camera_calibration(env.sim, camera, *depth.shape[:2])
        return {camera + '_calibration_depth': np.r_[calibration, step, convention]}

    def attach_sensor_metadata(self, env, camera_names):
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

        runtime = env.perturbation_runtime
        official_transform = runtime.transform_observation
        convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]

        def transform(observation, step):
            fields = {camera + '_depth': observation[camera + '_depth'] for camera in camera_names}
            for camera in camera_names:
                fields.update(self.sensor_fields(env, camera, observation, step, convention))
            # RGB and depth suffixes, including calibration arrays, enter the same
            # official observation transform before any sensor leaves the worker.
            transformed = official_transform({**observation, **fields}, step)
            self.sensor_frame = {key: transformed[key] for key in fields}
            self.sensor_audit = runtime.diagnostics()
            return transformed

        runtime.transform_observation = transform

    def reset(self, init_state_id, seed):
        return self._extend(super().reset(init_state_id, seed))

    def step(self, action):
        return self._extend(super().step(action))

    def _extend(self, result):
        result['observation'].update(self.sensor_frame)
        result['sensor_audit'] = self.sensor_audit
        return result


class DualResolutionAdapter(RGBDAdapter):
    """Pair native 256 policy views with the original 1024 geometry sensors."""

    supported_cases = {'BASE', 'D07', 'D10'}

    def create(self, spec):
        if (spec['camera_width'], spec['camera_height']) != (1024, 1024):
            raise ValueError('Dual-resolution geometry requires 1024x1024')
        return super().create(spec)

    def attach_sensor_metadata(self, env, camera_names):
        from robosuite import macros
        from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
        from robosuite.utils.observables import sensor

        convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        originals = env._create_camera_sensors
        samples = {}
        self.paired_samples = samples

        def pair(camera, high_sensor):
            @sensor(modality="image")
            def capture(cache):
                high = high_sensor(cache)
                sim = env.sim
                low, low_depth = sim.render(POLICY_SIZE, POLICY_SIZE, camera_name=camera, depth=True)
                samples[camera] = (
                    high, low[::convention], low_depth[::convention, :, None],
                    self.camera_calibration(sim, camera, *high.shape[:2]),
                    self.camera_calibration(sim, camera, POLICY_SIZE, POLICY_SIZE),
                )
                return high

            return capture

        def camera_sensors(camera, *args, **kwargs):
            sensors, names = originals(camera, *args, **kwargs)
            if camera in camera_names:
                index = names.index(camera + '_image')
                sensors[index] = pair(camera, sensors[index])
            return sensors, names

        # Robosuite rebuilds observables on hard reset. Wrap both the factory
        # and the current sensors so each low view is acquired with its high view.
        env._create_camera_sensors = camera_sensors
        for camera in camera_names:
            name = camera + '_image'
            observable = env._observables[name]
            env.modify_observable(name, 'sensor', pair(camera, observable._sensor))
        super().attach_sensor_metadata(env, camera_names)

    def sensor_fields(self, env, camera, observation, step, convention):
        high, rgb, depth, high_cal, low_cal = self.paired_samples[camera]
        observed = observation[camera + '_image']
        if high is not observed and not np.array_equal(high, observed):
            raise RuntimeError(f'RGB sample does not match paired render for {camera}')
        return {
            camera + '_calibration_depth': np.r_[high_cal, step, convention],
            camera + '_policy_image': rgb,
            camera + '_policy_depth': depth,
            camera + '_policy_calibration_depth': np.r_[low_cal, step, convention],
        }


class SharedPrefixAdapter(DualResolutionAdapter):
    """Add audit-only simulator state evidence for the matched-prefix study."""

    def _extend(self, result):
        import hashlib

        result = super()._extend(result)
        sim = self._env.env.sim
        data = sim.data._data
        state = {
            name: hashlib.sha256(np.ascontiguousarray(getattr(data, name)).tobytes()).hexdigest()
            for name in ('qpos', 'qvel', 'act', 'ctrl', 'qacc_warmstart', 'qfrc_applied', 'xfrc_applied')
        }
        result['sensor_audit'] = {**result['sensor_audit'], 'shared_prefix_state': {'time': sim.data.time, **state}}
        return result
