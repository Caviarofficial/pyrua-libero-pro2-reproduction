"""Run real CPU SAM3 text/point inference under the final local dependency lock."""
import os,subprocess,time,json,signal
from pathlib import Path
from rpent.utils.rpc.http_rpc import HttpRpcClient
root=Path(os.environ['PYRUA_FORMAL_ROOT']);previous=json.loads((root.parent/'formal-v1/acceptance/sam3-cpu-qualification.json').read_text());python=os.environ['PYRUA_PYTHON'];log=(root/'acceptance/sam3-final-lock.log').open('wb');process=subprocess.Popen([python,'-m','rpent.robots.components.sam3_server','--transport','http','--host','127.0.0.1','--port','19786'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
try:
 client=HttpRpcClient('http://127.0.0.1:19786');deadline=time.monotonic()+180
 while True:
  if process.poll() is not None:raise RuntimeError('SAM service exited')
  try:
   if client.call('healthz',timeout_s=2).get('status')=='ok':break
  except Exception:pass
  if time.monotonic()>deadline:raise TimeoutError('SAM startup')
  time.sleep(1)
 command=[python,str(Path(__file__).resolve().parent.parent/'qualify_sam3_cpu.py'),'--image',previous['image'],'--out',str(root/'acceptance/sam3-final-lock.json')];subprocess.run(command,check=True)
finally:
 if process.poll() is None:
  os.killpg(process.pid,signal.SIGTERM)
  try:process.wait(timeout=30)
  except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
 log.close()
