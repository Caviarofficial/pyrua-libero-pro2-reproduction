"""Install passive state/XML auditing, outside the agent's tool surface."""
import os,difflib,json,hashlib
from pathlib import Path
root=Path(os.environ['PYRUA_FORMAL_ROOT']);changes=[]
def edit(path,old,new):
 text=path.read_text();assert text.count(old)==1,(path,old);out=text.replace(old,new);path.write_text(out);changes.append({'path':str(path),'before_sha256':hashlib.sha256(text.encode()).hexdigest(),'after_sha256':hashlib.sha256(out.encode()).hexdigest(),'diff':''.join(difflib.unified_diff(text.splitlines(True),out.splitlines(True)))})
venv=root/'venv/lib/python3.11/site-packages/rlinf/envs/libero/venv.py'
edit(venv,'            elif cmd == "seed":', '''            elif cmd == "study_snapshot":
                # Passive evaluator-only receipt; never returned to the planner.
                rob = getattr(env, "env", env)
                while hasattr(rob, "env"):
                    rob = rob.env
                p.send({"state": rob.sim.get_state().flatten(), "xml": rob.sim.model.get_xml()})
            elif cmd == "seed":''')
p=root/'rpent/robots/libero/env_server.py'
edit(p,'        obs, info = self._env.reset()\n', '''        obs, info = self._env.reset()
        if os.environ.get("PYRUA_AUDIT_DIR"):
            from pathlib import Path
            import hashlib, json
            folder = Path(os.environ["PYRUA_AUDIT_DIR"])
            folder.mkdir(parents=True, exist_ok=True)
            worker = self._env.env.workers[0]
            worker.parent_remote.send(["study_snapshot", None])
            snapshot = worker.parent_remote.recv()
            np.save(folder / "settled-state.npy", snapshot["state"])
            (folder / "scene.xml").write_text(snapshot["xml"])
            (folder / "initial-state.json").write_text(json.dumps({
                "state_sha256": hashlib.sha256(np.asarray(snapshot["state"]).tobytes()).hexdigest(),
                "xml_sha256": hashlib.sha256(snapshot["xml"].encode()).hexdigest(),
                "meta": self._meta,
            }, indent=2) + "\\n")
''')
(root/'audit/passive-observation-patches.json').write_text(json.dumps(changes,indent=2)+'\n')
