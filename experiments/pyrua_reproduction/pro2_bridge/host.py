"""Attach the Pro2.0 environment to the frozen PyRUA/RPent LIBERO API."""


def build_robot(env, output_dir, *, memory, model=None, sam3_client=None):
    from pyrualean.hosts.common import RpentBackend
    from pyrualean.libero import LiberoRobot
    from robots.libero.toolkit import LiberoToolkit
    from rpent.dashboard.events import NullDashboardEventSink

    class OfficialSuccessToolkit(LiberoToolkit):
        def execute_tool(self, name, input_dict):
            barrier = env.action_barrier
            if barrier is None:
                return super().execute_tool(name, input_dict)
            barrier.primitive = name
            try:
                return super().execute_tool(name, input_dict)
            finally:
                barrier.primitive = None

        def solved(self):
            return env.success

    toolkit = OfficialSuccessToolkit(
        runtime_kwargs={'env': env, 'model': model, 'sam3_client': sam3_client},
        dashboard_events=NullDashboardEventSink(), memory=memory,
        mode='evaluation', state_output_dir=output_dir,
    )
    return LiberoRobot(RpentBackend(toolkit)), toolkit
