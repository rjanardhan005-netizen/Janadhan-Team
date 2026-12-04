"""Read-only PhytoSim web monitor. Uses no torch, checkpoint loading or inference."""
import argparse
from collections import deque
from datetime import datetime, timedelta, timezone
import hmac
import ipaddress
import json
import math
from pathlib import Path
import secrets
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import plotly
import psutil
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/akm-paper-v2-stable01"
AUDIT = ROOT / "reports/MASTER_INDEPENDENT_AUDIT"
SFT = ROOT / "runs/akm-paper-v2-stable01-sft5k"
UI = Path(__file__).with_name("project_monitor.html")
PLOT = Path(plotly.__file__).parent / "package_data/plotly.min.js"
lock = threading.RLock()
cache = {}


def read(path, default=None):
    try:
        stamp = path.stat().st_mtime_ns
        if path not in cache or cache[path][0] != stamp:
            cache[path] = stamp, json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        pass
    return cache.get(path, (0, default))[1]


class Feed:
    def __init__(self, name, limit):
        self.path = RUN / name
        self.offset = 0
        self.rows = deque(maxlen=limit)

    def update(self):
        try:
            with self.path.open("rb") as stream:
                if self.offset > self.path.stat().st_size:
                    self.rows.clear()
                    self.offset = 0
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    try:
                        self.rows.append(json.loads(line))
                    except ValueError:
                        continue
        except OSError:
            pass
        return list(self.rows)


def hardware():
    v = psutil.virtual_memory()
    out = dict(cpu=psutil.cpu_percent(), ram=v.used/2**30, ramTotal=v.total/2**30,
               disk=shutil.disk_usage(ROOT).free/2**30)
    try:
        answer = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        name,*nums = answer.stdout.splitlines()[0].split(",")
        out["name"] = name.strip()
        for k,num in zip(("gpu","vram","vramTotal","temp","power"),nums):
            try:out[k] = float(num)
            except ValueError:pass
    except (OSError, subprocess.SubprocessError, IndexError):
        pass
    return out


def pack(rows, keys, limit=480):
    """Preserve first, last and gradient extremes in each display bucket."""
    width = max(1, math.ceil(len(rows)/(limit/4)))
    selected = []
    for i in range(0,len(rows),width):
        block=rows[i:i+width]
        grad = lambda x: x.get("raw_grad_norm",x.get("grad_norm",0)) or 0
        for item in sorted({x["step"]:x for x in [block[0],min(block,key=grad),max(block,key=grad),block[-1]]}.values(),key=lambda x:x["step"]):
            selected.append([item.get(k) for k in keys])
    return selected


fields=["step","train_loss","ma_loss","raw_grad_norm","clipped_grad_norm","lr","inst_tok_s","total_tokens_done"]
steps=Feed("metrics_steps.jsonl",120000)
evaluations=Feed("metrics_evals.jsonl",300)
events=Feed("events.jsonl",120)
payload=b"{}"


def project():
    get=lambda p:read(p,{})
    vision=get(AUDIT/"vision-measurements.json")
    rag=get(ROOT/"data/rag/akm_rag_contract.json")
    corpus=get(AUDIT/"REPRODUCIBILITY_MANIFEST.json")
    sft=get(AUDIT/"sft-measurements.json")
    v3dir=ROOT/"experiments/phytosim_akm_v3/eval"
    v3runs={f.parent.name:get(f) for f in sorted((ROOT/"runs").glob("akm-v3-*/telemetry_state.json"))}
    v3scores={f.stem:get(f).get("summary",{}) for f in v3dir.glob("*.json") if f.stat().st_size<2000000}
    return dict(v3runs=v3runs,v3scores=v3scores,classes=vision.get("classes",{}),env=vision.get("environment",{}),grades=vision.get("severity",{}),
                cache=corpus.get("cache",{}),sft={k:x["counts"] for k,x in sft.get("splits",{}).items()},
                cv=get(ROOT/"runs/received/DINO/PhytoSim-PaperCVDDM-01/vision-run/eval-test.json"),
                rag=rag.get("eval_benchmark",{}),dps=get(ROOT/"runs/study-evaluation/dpsm_v2_held_site_season.json").get("arms",{}),
                chatA=get(RUN/"track_a_conversational_eval.json"),chatB=get(SFT/"conversational_acceptance.json"),
                nlg=get(SFT/"sft_eval_report.json").get("metrics",{}),qa=get(RUN/"step5k_generation_eval.json").get("prompts",[]),
                v1=get(ROOT/"runs/akm-freeze01/sft-run/eval-test.json"),checks=get(RUN/"stability_gate_prechecks.json"),
                audit=get(RUN/"audit_100pt_evidence.json").get("architecture",{}))


def sample():
    global payload
    failed = Feed("metrics_steps.jsonl",100000)
    failed.path=ROOT/"runs/akm-paper-v2/metrics_steps.jsonl"
    historic=pack(failed.update(),["step","ma_loss","grad_norm"])
    del failed
    while True:
        try:
            state=read(RUN/"telemetry_state.json",{})
            updated=state.get("updated_at")
            age=(datetime.now()-datetime.fromisoformat(updated)).total_seconds() if updated else None
            pid=state.get("pid")
            alive=psutil.pid_exists(pid) if pid else None
            status=state.get("status","Unavailable")
            if status.upper()=="RUNNING":
                status="Stopped" if alive is False else "Stale" if age is None or age>30 else "Live"
            rows=steps.update()
            snap=dict(state=state,status=status,age=age,time=time.time(),hw=hardware(),steps=pack(rows,fields),
                      evals=evaluations.update(),events=events.update(),failed=historic,project=project())
            blob=json.dumps(snap,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
            with lock:payload=blob
        except (ValueError,OSError,KeyError,TypeError) as e:
            print(type(e).__name__,str(e),flush=True)
        time.sleep(2.5)


def tls(ip):
    key=ec.generate_private_key(ec.SECP256R1())
    name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,"PhytoSim local monitor")])
    now=datetime.now(timezone.utc)
    cert=(x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
          .serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(minutes=5))
          .not_valid_after(now+timedelta(days=30)).add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip)]),False)
          .sign(key,hashes.SHA256()))
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder)/"tls.pem"
        p.write_bytes(cert.public_bytes(serialization.Encoding.PEM)+key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        ctx.load_cert_chain(p)
    return ctx,cert.fingerprint(hashes.SHA256()).hex(":")


def serve(ip,port):
    ctx,fingerprint=tls(ip)
    network=ipaddress.ip_interface(f"{ip}/{args.prefix}").network
    access=secrets.token_urlsafe(32)
    mobile=f"https://{ip}:{port}"
    local=f"http://127.0.0.1:{port}"
    attempts={}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*unused):pass
        def output(self,body,mime,code=200,cookie=None):
            self.send_response(code)
            self.send_header("Content-Type",mime)
            self.send_header("Cache-Control","private, max-age=86400" if self.path=="/plot.js" else "no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("X-Frame-Options","DENY")
            if cookie:self.send_header("Set-Cookie",cookie)
            self.send_header("Content-Length",str(len(body)));self.end_headers()
            try:self.wfile.write(body)
            except (ConnectionError,ssl.SSLError):pass
        def allowed(self):
            local_side=self.server.server_address[0]=="127.0.0.1"
            expected=f"127.0.0.1:{port}" if local_side else f"{ip}:{port}"
            if self.headers.get("Host")!=expected:return False
            return local_side or ipaddress.ip_address(self.client_address[0]) in network
        def do_GET(self):
            if not self.allowed():return self.output(b"Forbidden","text/plain",403)
            local_side=self.server.server_address[0]=="127.0.0.1"
            ok=local_side or any(hmac.compare_digest(x.strip(),"phyto="+access) for x in self.headers.get("Cookie","").split(";"))
            if not ok:
                if self.path!="/":return self.output(b"Pair device first","text/plain",401)
                return self.output(b'<meta name="viewport" content="width=device-width"><body style="background:#101719;color:#dbeae6;font:18px system-ui;padding:8vw"><h1>PhytoSim</h1><p>Enter the pairing code shown under Mobile access on the controller.</p><form method="post" action="/pair"><input name="code" required autocomplete="off"><button>Pair device</button></form>',"text/html")
            if self.path=="/":return self.output(UI.read_bytes(),"text/html; charset=utf-8")
            if self.path=="/plot.js":return self.output(PLOT.read_bytes(),"application/javascript")
            if self.path=="/api/live":return self.output(payload,"application/json")
            if self.path=="/api/pair" and local_side:
                return self.output(json.dumps(dict(code=pair,url=mobile,fingerprint=fingerprint)).encode(),"application/json")
            return self.output(b"Missing","text/plain",404)
        def do_POST(self):
            from urllib.parse import parse_qs
            if not self.allowed() or self.path!="/pair" or self.server.server_address[0]=="127.0.0.1":return self.output(b"Forbidden","text/plain",403)
            who=self.client_address[0]
            with lock:
                recent=[x for x in attempts.get(who,[]) if time.time()-x<60]
                attempts[who]=recent
                if len(recent)>=6:return self.output(b"Retry in one minute","text/plain",429)
                recent.append(time.time())
            size=self.headers.get("Content-Length","")
            if not size.isdigit() or not 0<int(size)<200:return self.output(b"Invalid","text/plain",400)
            code=parse_qs(self.rfile.read(int(size)).decode("ascii","ignore")).get("code",[""])[0]
            if not hmac.compare_digest(code,pair):return self.output(b"Incorrect code","text/plain",403)
            self.output(b'<meta http-equiv="refresh" content="0; url=/">Paired.',"text/html",cookie="phyto="+access+"; Path=/; Secure; HttpOnly; SameSite=Strict")
    pair=secrets.token_hex(6)
    a=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    b=ThreadingHTTPServer((str(ip),port),Handler)
    b.socket=ctx.wrap_socket(b.socket,server_side=True)
    threading.Thread(target=sample,daemon=True).start()
    threading.Thread(target=b.serve_forever,daemon=True).start()
    a.serve_forever()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wifi",required=True,type=ipaddress.IPv4Address)
    parser.add_argument("--prefix",type=int,default=24)
    parser.add_argument("--port",type=int,default=8766)
    args=parser.parse_args()
    if not args.wifi.is_private:parser.error("A private Wi-Fi address is required")
    serve(args.wifi,args.port)
