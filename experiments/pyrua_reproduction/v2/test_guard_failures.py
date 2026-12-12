"""Concrete failure receipts: reject, partial SSE, refused connection."""
import json,threading,urllib.request,urllib.error
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from request_guard import RequestGuard

def request(url):
 try:
  with urllib.request.urlopen(urllib.request.Request(url+'/responses',data=b'{"model":"gpt-6-astra"}',headers={'Content-Type':'application/json'}),timeout=10) as r:r.read()
 except (urllib.error.URLError,ConnectionError):pass

def test_429_and_partial_sse_are_retained(tmp_path):
 class Handler(BaseHTTPRequestHandler):
  def log_message(self,*_):pass
  def do_POST(self):
   self.rfile.read(int(self.headers['Content-Length']))
   if self.path.endswith('/responses') and self.server.requests==0:
    self.server.requests+=1;self.send_response(429);self.send_header('Content-Length','0');self.end_headers()
   else:
    self.send_response(200);self.send_header('Content-Type','text/event-stream');self.send_header('Content-Length','0');self.end_headers()
 backend=ThreadingHTTPServer(('127.0.0.1',0),Handler);backend.requests=0;threading.Thread(target=backend.serve_forever,daemon=True).start()
 guard=RequestGuard(f'http://127.0.0.1:{backend.server_port}',2,tmp_path/'ledger.jsonl',mock=True);guard.start()
 try:
  request(guard.url);request(guard.url);request(guard.url)
  rows=[json.loads(l) for l in guard.ledger.read_text().splitlines()]
  assert guard.forwarded==2 and guard.denied==1
  assert any(r['event']=='upstream_error' and r['status']==429 for r in rows)
  assert not any(r['event']=='response_completed' for r in rows)
 finally:guard.close();backend.shutdown();backend.server_close()

def test_connection_refused_has_sanitized_cause(tmp_path):
 import socket
 with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
 guard=RequestGuard(f'http://127.0.0.1:{port}',1,tmp_path/'ledger.jsonl',mock=True);guard.start()
 try:
  request(guard.url);rows=[json.loads(l) for l in guard.ledger.read_text().splitlines()];failure=next(r for r in rows if r['event']=='transport_error')
  assert failure['phase']=='connect_or_response_headers'
  assert failure['cause_type']=='ConnectionRefusedError' and failure['errno'] is not None
  assert 'message' not in failure and 'headers' not in failure
 finally:guard.close()
