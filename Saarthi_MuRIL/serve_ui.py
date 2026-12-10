"""Local browser tester for explicit MuRIL releases. No care actions."""
import argparse
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parent
MAX_BODY=32768
MAX_CHARACTERS=4096


def reader_status(reader) -> dict:
    config = reader.config
    release = config.get('model_release', config.get('version', 3))
    return {'ready': True, 'model': f'Saarthi Care MuRIL v{release}',
            'model_release': release, 'device': 'CPU', 'preview_only': True,
            'calibrated': release in (5, '5.1', '5.2') and hasattr(reader, 'calibration')}


def parse_input(body: bytes) -> str:
    """Validate a single transcript without changing its Unicode offsets."""
    payload=json.loads(body)
    if not isinstance(payload,dict) or not isinstance(payload.get('text'),str):
        raise ValueError('Provide a text string.')
    text=payload['text']
    if not text.strip():raise ValueError('Enter a command to interpret.')
    if len(text)>MAX_CHARACTERS:raise ValueError(f'Use at most {MAX_CHARACTERS} characters.')
    return text


class LocalServer(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True

    def __init__(self,address: tuple,reader):
        super().__init__(address,Handler)
        self.reader=reader
        self.inference_lock=threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version='SaarthiLocal/3'

    def respond(self,status: int,body: bytes,content_type: str='application/json; charset=utf-8',elapsed_ms=None) -> None:
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        if elapsed_ms is not None:self.send_header('X-Inference-Ms',f'{elapsed_ms:.1f}')
        self.end_headers()
        self.wfile.write(body)

    def json_response(self,status: int,payload,elapsed_ms=None) -> None:
        self.respond(status,json.dumps(payload,ensure_ascii=False,allow_nan=False).encode('utf-8'),elapsed_ms=elapsed_ms)

    def permitted(self) -> bool:
        allowed={f'localhost:{self.server.server_port}',f'127.0.0.1:{self.server.server_port}'}
        if self.headers.get('Host') not in allowed:
            self.json_response(403,{'error':'This interface accepts local requests only.'});return False
        origin=self.headers.get('Origin')
        if origin is not None and origin not in {'http://'+host for host in allowed}:
            self.json_response(403,{'error':'Cross-origin requests are not accepted.'});return False
        return True

    def do_GET(self) -> None:
        if not self.permitted():return
        path=urlsplit(self.path).path
        if path=='/':
            self.respond(200,(ROOT/'ui/index.html').read_bytes(),'text/html; charset=utf-8')
        elif path=='/api/status':
            self.json_response(200,reader_status(self.server.reader))
        elif path=='/favicon.ico':
            self.respond(204,b'')
        else:self.json_response(404,{'error':'Not found.'})

    def do_POST(self) -> None:
        if not self.permitted():return
        if urlsplit(self.path).path!='/api/predict':
            self.json_response(404,{'error':'Not found.'});return
        if self.headers.get('Content-Type','').split(';')[0].strip().lower()!='application/json':
            self.json_response(415,{'error':'Use application/json.'});return
        try:length=int(self.headers.get('Content-Length','0'))
        except ValueError:
            self.json_response(400,{'error':'Invalid Content-Length.'});return
        if length<1:
            self.json_response(400,{'error':'A JSON body is required.'});return
        if length>MAX_BODY:
            self.json_response(413,{'error':'The request is too large.'});return
        try:
            text=parse_input(self.rfile.read(length))
        except (json.JSONDecodeError,UnicodeDecodeError,RecursionError):
            self.json_response(400,{'error':'Invalid JSON encoding.'});return
        except ValueError as error:
            self.json_response(422,{'error':str(error)});return
        try:
            with self.server.inference_lock:
                started=time.perf_counter()
                predictions=self.server.reader.predict_many([text])
                elapsed=(time.perf_counter()-started)*1000
            self.json_response(200,predictions,elapsed)
        except ValueError as error:
            self.json_response(422,{'error':str(error)})
        except Exception:
            traceback.print_exc()
            self.json_response(500,{'error':'Inference failed. See the local server log.'})


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--model',type=Path,default=ROOT/'model_v3')
    parser.add_argument('--base',help='Optional local copy of the pinned Google MuRIL base.')
    parser.add_argument('--cpu-threads',type=int,default=4)
    parser.add_argument('--candidate',choices=('A','B'),default='B',help='v5.2 pipeline candidate; B requires its frozen release evidence.')
    args=parser.parse_args()
    if not 0<=args.port<=65535 or args.cpu_threads<1:parser.error('Invalid port or CPU thread count.')
    import torch
    torch.set_num_threads(args.cpu_threads)
    config=json.loads((args.model/'config.json').read_text())
    release=config.get('model_release',config.get('version',3))
    print(f'Loading the selected MuRIL v{release} checkpoint...',flush=True)
    if release=='5.2':
        if args.candidate=='B':
            from predict_v52_release import SaarthiMuRILV52Release
            reader=SaarthiMuRILV52Release(args.model,base=args.base)
        else:
            from predict_v52 import SaarthiMuRILV52
            reader=SaarthiMuRILV52(args.model,base=args.base)
    elif release=='5.1':
        from predict_v51 import SaarthiMuRILV51
        reader=SaarthiMuRILV51(args.model,base=args.base)
    elif release==5:
        from predict_v5 import SaarthiMuRILV5
        reader=SaarthiMuRILV5(args.model,base=args.base)
    else:
        from predict import SaarthiMuRIL
        reader=SaarthiMuRIL(args.model,base=args.base)
    server=LocalServer(('127.0.0.1',args.port),reader)
    print(f'Saarthi test interface: http://127.0.0.1:{server.server_port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
