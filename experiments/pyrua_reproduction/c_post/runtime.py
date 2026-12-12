"""Run both arms through immutable v2 native B runtime; vary only C API source."""
import argparse,os,sys,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;BASE=Path(os.environ['PYRUA_BASELINE_ROOT']);ROOT=Path(os.environ['PYRUA_PILOT_ROOT'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--condition',choices=['B','C_post'],required=True);p.add_argument('--suite',required=True);p.add_argument('--task',required=True);p.add_argument('--seed',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 src=ROOT/'candidate-src';parts=[x for x in os.environ['PYTHONPATH'].split(os.pathsep) if x!=str(src)]
 if a.condition=='C_post':parts.insert(0,str(src));os.environ['PYRUA_POST_AUDIT']=str(a.out/'postcondition-events.jsonl')
 else:os.environ.pop('PYRUA_POST_AUDIT',None)
 os.environ['PYTHONPATH']=os.pathsep.join(parts)
 # sys.path must match the subprocess environment for import evidence.
 sys.path[:0]=parts
 import pyrualean.libero
 actual=Path(pyrualean.libero.__file__).resolve();expected=(src if a.condition=='C_post' else BASE/'pyrua/src')/'pyrualean/libero.py';assert actual==expected.resolve()
 sys.path.insert(0,str(HERE.parent/'v2'));import runtime as native
 # PyRUA supplies its module-local catalog via -c, overriding the config path.
 # Bind that exact file, not a symlink parent or the surrounding study tree.
 original_home_config=native.home_config
 def visible_catalog_home(*args,**kwargs):
  result=original_home_config(*args,**kwargs)
  home=result[0];spec_path=home/'isolation.json';spec=json.loads(spec_path.read_text())
  source_catalog=actual.parent/'codex-catalog-gpt-6-astra-fallback.json'
  spec['read_only'].append(str(source_catalog));spec_path.write_text(json.dumps(spec)+'\n')
  return result
 native.home_config=visible_catalog_home
 sys.argv=[str(HERE/'runtime.py'),'B','--suite',a.suite,'--task',a.task,'--seed',a.seed,'--out',str(a.out)]
 try:native.main()
 finally:
  if a.out.exists():
   (a.out/'pilot-condition.json').write_text(json.dumps({'condition':a.condition,'native_runtime_arm':'B','module_file':str(actual),'module_sha256':hashlib.sha256(actual.read_bytes()).hexdigest(),'native_runtime_file':native.__file__,'source_env':os.environ['PYTHONPATH'],'only_C_API_docs_and_optional_wrappers_differ':True},ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':main()
