"""Isolated, opt-in integration with the frozen Pro2 play lifecycle."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from threading import Lock
import subprocess
import time
from unittest.mock import patch

from .closure import EpisodeClosure
from .guard import ResponseGuard
from .mcp_delivery import watch_tool_delivery
from .pro2_terminal import bind_steps
from .terminal import Phase


class PlannerProcess:
    """Only intercept wait on the one planner process created by frozen play."""
    def __init__(self, child, closure):
        self.child = child
        self.closure = closure

    def __getattr__(self, name):
        return getattr(self.child, name)

    def wait(self, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        gate = self.closure.gate
        while True:
            code = self.child.poll()
            if code is not None:
                return code
            if gate.phase is Phase.FAULT:
                self.child.terminate()
                return self.child.wait(timeout=5)
            with self.closure.changed:
                ready = self.closure.ready_to_stop()
                if not ready:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise subprocess.TimeoutExpired(self.child.args, timeout)
                    self.closure.changed.wait(0.1 if remaining is None else min(0.1, remaining))
                    continue
            return self.closure.wait_and_stop(self.child, 5)


class PlayAdapter:
    def __init__(self, *, upstream, home, out, mock=False, transform=None, terminal_enabled=True, cost=None, vision_factory=None):
        self.upstream = upstream
        self.home = Path(home).resolve()
        self.out = Path(out).resolve()
        self.mock = mock
        self.transform = transform
        self.terminal_enabled = terminal_enabled
        self.cost = cost
        self.vision_factory = vision_factory
        self.vision_dispatch = None
        self.closure = None
        self.guard = None
        self.stack = ExitStack()
        self.record_lock = Lock()
        self.ledger = self.out.parent / 'requests.jsonl'

    def record(self, event):
        with self.record_lock, self.ledger.open('a') as stream:
            stream.write(json.dumps({'time_unix': time.time(),
                                     'monotonic_ns': time.monotonic_ns(), **event}) + '\n')

    def remote_factory(self, original):
        def construct(*args, **kwargs):
            remote = original(*args, **kwargs)
            reset = remote.reset

            def wrapped_reset(*reset_args, **reset_kwargs):
                result = reset(*reset_args, **reset_kwargs)
                if self.closure is not None:
                    raise RuntimeError('Candidate supports one official reset per process')
                self.closure = EpisodeClosure(remote.episode_id, remote.session_id, self.record, cost=self.cost)
                if self.terminal_enabled:
                    bind_steps(remote, self.closure)
                return result

            remote.reset = wrapped_reset
            return remote
        return construct

    def mcp_factory(self, original):
        def build(*args, **kwargs):
            app = original(*args, **kwargs)
            if not self.terminal_enabled:
                return app
            if self.closure is None:
                raise RuntimeError('MCP must be created after the official reset')
            return watch_tool_delivery(app, self.closure)
        return build

    def spawn(self, argv, *args, **kwargs):
        if self.closure is None or self.guard is not None:
            raise RuntimeError('Expected a single frozen planner launch after reset')
        if not isinstance(argv, list) or argv[1:2] != ['exec'] or not kwargs.get('start_new_session'):
            raise RuntimeError('Unexpected planner launch')
        expected_plan = os.environ.get('PYRUA_PRO2_EXPECTED_PLAN')
        expected_initial = os.environ.get('PYRUA_PRO2_EXPECTED_INITIAL_STATE')
        if expected_plan or expected_initial:
            rows = (self.out / 'pro2-events.jsonl').read_text().splitlines()
            reset = next((row for line in rows if (row := json.loads(line))['event'] == 'observation'
                          and row['step'] == 0), None)
            state = (reset or {}).get('reproducibility') or {}
            for name, expected in [('perturbation_plan_fingerprint', expected_plan),
                                   ('initial_state_fingerprint', expected_initial)]:
                if expected and state.get(name) != expected:
                    raise RuntimeError(f'Official reset differs in {name}')
        env = kwargs.get('env') or {}
        # Force the loopback provider through an argv override without editing
        # the baseline TOML or changing the configured provider identity.
        if Path(env.get('CODEX_HOME', '')).resolve() != self.home:
            raise RuntimeError('Unexpected planner credentials/configuration directory')
        self.guard = self.stack.enter_context(ResponseGuard(
            self.closure, self.upstream, mock=self.mock,
            transform=self.transform(self.out) if callable(self.transform) else self.transform,
            before_forward=self.vision_dispatch.before_forward if self.vision_dispatch else None,
        ))
        base_url = self.guard.url.removesuffix('/responses')
        argv = [*argv[:2], '-c', 'model_providers.study_guard.base_url=' + json.dumps(base_url), *argv[2:]]
        self.record({'event': 'candidate_planner_launch', 'terminal_enabled': self.terminal_enabled,
                     'mock_provider': self.mock})
        # The frozen planner filters its environment. Pass only the wrapper's
        # portable executable locations to the child that consumes them.
        portable = {key: os.environ[key] for key in
                    ('PYRUA_TP_NODE', 'PYRUA_TP_CODEX_ROOT', 'PYRUA_TP_CODEX_ENTRY')
                    if key in os.environ}
        if portable:
            kwargs['env'] = {**env, **portable}
        child = subprocess.Popen(argv, *args, **kwargs)
        self.stack.callback(self._cleanup_child, child)
        return PlannerProcess(child, self.closure)

    @staticmethod
    def _cleanup_child(child):
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)

    def verify_archive(self):
        if self.closure is None:
            raise RuntimeError('No official session reached the candidate')
        gate = self.closure.gate
        wire = [json.loads(line) for line in self.ledger.read_text().splitlines()]
        admitted = [row['index'] for row in wire if row['event'] == 'request_admitted']
        completed = [row['index'] for row in wire if row['event'] == 'response_completed']
        if not admitted or len(completed) != len(admitted) or set(admitted) != set(completed):
            raise RuntimeError('Incomplete planner request ledger')
        if any(row['event'] in {'cost_admission_denied', 'cost_ceiling_exceeded'} for row in wire):
            raise RuntimeError('Provider cost envelope stopped the candidate')
        if any(row.get('transform') == 'unsupported' for row in wire):
            raise RuntimeError('Input candidate returned an unsupported request shape')
        if any(row['event'] in {'upstream_error', 'transport_error'} for row in wire):
            raise RuntimeError('Planner transport reported a genuine error')
        if gate.phase is Phase.RUNNING:
            result = json.loads((self.out / 'result.json').read_text())
            if result.get('codex_returncode') != 0 or result['status'] != 'completed':
                raise RuntimeError('Frozen planner did not exit normally')
            return
        if gate.phase is Phase.TOOL_FLUSHED and not self.closure.pending:
            # The CLI can finish voluntarily before it submits a new request.
            # Preserve the frozen result and keep local avoidance at zero.
            self.record({'event': 'planner_exited_without_pending_tail'})
            return
        if gate.phase is not Phase.PLANNER_STOPPED:
            raise RuntimeError(f'Incomplete terminal closure: {gate.phase.name}')
        events = (self.out / 'pro2-events.jsonl').read_text().splitlines()
        official = [row for line in events if (row := json.loads(line))['event'] == 'official_outcome']
        result = json.loads((self.out / 'result.json').read_text())
        if (len(official) != 1 or result['environment_success'] != gate.receipt.success
                or result.get('codex_returncode') not in (0, -15) or result['status'] != 'completed'):
            raise RuntimeError('Frozen play did not persist a clean terminal result')
        if not (self.out / 'calls.jsonl').is_file() or not (self.out / 'tool_turns.json').is_file():
            raise RuntimeError('Frozen play evidence is incomplete')
        if not (self.out / 'episode.mp4').is_file():
            raise RuntimeError('Frozen play did not persist the episode video')
        if len(bytes.fromhex(official[0]['action_chain_hash'])) != 32:
            raise RuntimeError('Invalid official action chain')
        self.closure.finish(lambda: official[0], self._archive_result)

    def _archive_result(self, official):
        path = self.out / 'v3-close.json'
        data = {'close_origin': 'runtime_terminal', 'official': official,
                'tool_log': 'tool_turns.json', 'call_log': 'calls.jsonl'}
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n')
        tmp.replace(path)

    def build_robot(self, original):
        def build(env, *args, **kwargs):
            pair = original(env, *args, **kwargs)
            if self.vision_factory is not None:
                self.vision_dispatch = self.vision_factory(pair[1], env, self.record, self.stack)
            return pair
        return build

    def run(self, play_args):
        from pyrualean import mcp_server, play
        from pyrualean.hosts import rpent_libero
        from ..pro2_bridge import model_play

        if self.ledger.exists():
            raise FileExistsError(self.ledger)

        class PlaySubprocess:
            def __getattr__(self, key):
                return getattr(subprocess, key)

        owned_subprocess = PlaySubprocess()
        owned_subprocess.Popen = self.spawn
        with self.stack:
            self.stack.enter_context(patch.object(play, 'subprocess', owned_subprocess))
            self.stack.enter_context(patch.object(rpent_libero, 'boot', model_play.boot))
            self.stack.enter_context(patch.object(model_play, 'build_robot', self.build_robot(model_play.build_robot)))
            self.stack.enter_context(patch.object(model_play, 'RemoteLiberoEnv',
                                                  self.remote_factory(model_play.RemoteLiberoEnv)))
            self.stack.enter_context(patch.object(mcp_server, '_build_asgi_app',
                                                  self.mcp_factory(mcp_server._build_asgi_app)))
            code = play.main(play_args)
            if code == 0:
                self.verify_archive()
            return code
