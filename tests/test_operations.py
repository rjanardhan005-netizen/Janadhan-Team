import os,subprocess,sys,tempfile,zipfile,json,sqlite3,socket,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def test_windows_launcher_duplicate_stop_backup_restore():
    if os.name!='nt':return
    with tempfile.TemporaryDirectory(dir=ROOT/'validation') as temp:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        data=Path(temp)/'data';env={**os.environ,'PHYTO_DATA_DIR':str(data),'PHYTO_PORT':str(port),'DATABASE_URL':''}
        def call(action,*args):
            return subprocess.run(['cmd.exe','/d','/c',str(ROOT/(action+'_PHYTOSIM.bat')),*args],cwd=ROOT,env=env,check=True,capture_output=True,text=True,timeout=45).stdout
        try:
            call('START','--no-browser');pid=json.loads((data/'server.json').read_bytes())
            call('START','--no-browser');assert json.loads((data/'server.json').read_bytes())==pid
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(f'http://127.0.0.1:{port}/api/health',timeout=3) as r:assert json.load(r)['status']=='ready'
        finally:call('STOP')
        z=Path(call('BACKUP').strip().splitlines()[-1])
        assert z.parent.resolve()==(ROOT/'backups').resolve()
        try:
            with zipfile.ZipFile(z) as f:assert 'fieldwork.sqlite' in json.loads(f.read('SHA256.json'))
            call('RESTORE',str(z))
            from contextlib import closing
            with closing(sqlite3.connect(data/'fieldwork.sqlite')) as c:assert c.execute('select count(*) from crops').fetchone()[0]==13
            assert list(Path(temp).glob('data-before-restore-*'))
        finally:z.unlink(missing_ok=True)
