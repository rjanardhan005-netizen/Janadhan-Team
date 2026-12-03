"""Local deployment utilities. Starts only this workspace's CPU HTTP service."""
import argparse,hashlib,json,os,shutil,sqlite3,subprocess,sys,tempfile,time,urllib.request,webbrowser,zipfile
from pathlib import Path
import psutil
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
from backend.db import DATA
PORT=int(os.getenv('PHYTO_PORT','8974'));URL=f'http://127.0.0.1:{PORT}';pidfile=DATA/'server.json'
def status():
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(URL+'/api/health',timeout=2) as r:return json.load(r).get('service')=='phytosim-fieldwork'
    except OSError:return False
def proc():
    try:
        a=json.loads(pidfile.read_bytes());p=psutil.Process(a['pid'])
        if abs(p.create_time()-a['created'])<.01 and 'backend.main:app' in p.cmdline() and Path(p.cwd()).resolve()==ROOT:return p
    except (OSError,ValueError,psutil.Error):pass
def start(open_browser=True):
    if not (ROOT/'out/dashboard/index.html').is_file():raise SystemExit('Run SETUP_PHYTOSIM.bat to build the UI.')
    if not status():
        if not proc():
            with open(DATA/'server.log','ab') as log:
                child=subprocess.Popen([sys.executable,'-m','uvicorn','backend.main:app','--host','127.0.0.1','--port',str(PORT)],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),start_new_session=os.name!='nt')
            pidfile.write_text(json.dumps({'pid':child.pid,'created':psutil.Process(child.pid).create_time()}))
        for _ in range(75):
            if status():break
            time.sleep(.2)
        else:raise SystemExit('Startup failed. Inspect '+str(DATA/'server.log'))
    if not proc():raise SystemExit('Port is occupied by another instance.')
    print(URL,flush=True)
    if open_browser:webbrowser.open(URL+'/dashboard/')
def stop():
    p=proc()
    if p:
        p.terminate();p.wait(10)
    pidfile.unlink(missing_ok=True)
def filehash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def backup():
    if os.getenv('DATABASE_URL'):raise SystemExit('Use native database backup tools with external databases.')
    if proc():raise SystemExit('Stop Fieldwork before backing up its database and image files together.')
    dest=ROOT/'backups';dest.mkdir(exist_ok=True)
    z=dest/('fieldwork-'+str(time.time_ns())+'.zip');manifest={}
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as out:
        for f in DATA.rglob('*'):
            if not f.is_file() or f.name in ('server.log','server.json'):continue
            rel=f.relative_to(DATA).as_posix();out.write(f,rel);manifest[rel]=filehash(f)
        out.writestr('SHA256.json',json.dumps(manifest))
    print(z);return z
def restore(source):
    if proc() or status():raise SystemExit('Stop Fieldwork before restoring.')
    if os.getenv('DATABASE_URL'):raise SystemExit('Use native database restore tools with external databases.')
    with tempfile.TemporaryDirectory(dir=DATA.parent) as tmp,zipfile.ZipFile(source) as z:
        target=Path(tmp);m=json.loads(z.read('SHA256.json'))
        if set(m)!=(set(z.namelist())-{'SHA256.json'}) or 'fieldwork.sqlite' not in m:raise ValueError('Invalid manifest')
        for n,h in m.items():
            f=(target/n).resolve()
            if not f.is_relative_to(target) or ':' in n or '\\' in n:raise ValueError('Unsafe archive path')
            f.parent.mkdir(parents=True,exist_ok=True)
            with z.open(n) as src,f.open('xb') as out:shutil.copyfileobj(src,out)
            if filehash(f)!=h:raise ValueError('Hash mismatch')
        from contextlib import closing
        with closing(sqlite3.connect(target/'fieldwork.sqlite')) as c:
            if c.execute('pragma integrity_check').fetchone()[0]!='ok':raise ValueError('Invalid database')
        previous=DATA.with_name(DATA.name+'-before-restore-'+str(time.time_ns()));DATA.rename(previous)
        try:shutil.copytree(target,DATA)
        except BaseException:
            if DATA.exists():DATA.rename(DATA.with_name(DATA.name+'-failed-'+str(time.time_ns())))
            previous.rename(DATA);raise
        print('Preserved previous data at',previous)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['start','stop','backup','restore','admin']);a.add_argument('value',nargs='?');a.add_argument('--no-browser',action='store_true');x=a.parse_args()
    if x.action=='start':start(not x.no_browser)
    elif x.action=='stop':stop()
    elif x.action=='backup':backup()
    elif x.action=='restore':restore(x.value or input('Backup ZIP path: ').strip('"'))
    elif x.action=='admin':
        from backend.db import engine,users
        with engine.begin() as c:
            r=c.execute(users.update().where(users.c.email==x.value.lower()).values(role='admin'))
            if r.rowcount!=1:raise SystemExit('Account not found')
