"""Keep the documented constructor-seeding workaround only where native needs it."""
import os,json,difflib,hashlib
from pathlib import Path
root=Path(os.environ['PYRUA_FORMAL_ROOT']);changes=[]
for rel,needle in [('libero_env.py','                env = WorkerEnv(**param)'),('venv.py','                env = OffScreenRenderEnv(**data)')]:
 p=root/'venv/lib/python3.11/site-packages/rlinf/envs/libero'/rel;s=p.read_text();assert s.count(needle)==1
 indent=' '*16
 pre=indent+'if __import__("os").environ.get("PYRUA_CONSTRUCTOR_SEED") == "1":\n'+indent+'    import random\n'+indent+'    random.seed(seed)\n'+indent+'    np.random.seed(seed)\n'
 new=s.replace(needle,pre+needle);p.write_text(new);changes.append({'path':str(p),'before_sha256':hashlib.sha256(s.encode()).hexdigest(),'after_sha256':hashlib.sha256(new.encode()).hexdigest(),'diff':''.join(difflib.unified_diff(s.splitlines(True),new.splitlines(True)))})
(root/'audit/scene-determinism-patches.json').write_text(json.dumps(changes,indent=2)+'\n')
