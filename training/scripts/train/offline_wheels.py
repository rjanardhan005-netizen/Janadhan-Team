"""Lock the working controller dependency closure, reuse pip cache and resume official binary wheels."""
import argparse
import email
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import hashlib
import json
import os
import re
import shutil
import sys
import sysconfig
import time
import urllib.request
import zipfile
from html.parser import HTMLParser
from importlib import metadata
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

from pip._vendor.packaging.markers import default_environment
from pip._vendor.packaging.requirements import Requirement
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename

ROOT=Path(__file__).resolve().parents[2]
TAGS={tag:i for i,tag in enumerate(sys_tags())}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def closure():
    reqs=[Requirement(s) for s in (ROOT/'requirements.txt').read_text().splitlines()
          if s.strip() and not s.startswith(('#','-'))]
    env=default_environment()
    # The sandbox may omit PROCESSOR_ARCHITECTURE, but the worker is Windows AMD64.
    env.update(platform_machine='AMD64',sys_platform='win32',platform_system='Windows',os_name='nt')
    found={}
    while reqs:
        r=reqs.pop()
        if r.marker and not r.marker.evaluate(dict(env,extra='')):
            continue
        dist=metadata.distribution(r.name)
        key=canonicalize_name(r.name)
        if not r.specifier.contains(dist.version,prereleases=True):
            raise ValueError(f'{r} does not match installed {dist.version}')
        if key in found:
            continue
        found[key]=dist.version
        reqs.extend(Requirement(dep) for dep in dist.requires or [])
    return found


def fetch(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(url,timeout=120) as r:
                return r.read()
        except OSError:
            if i==4:
                raise
            time.sleep(2**i)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls=[]
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            self.urls.append(dict(attrs)['href'])


def artifact(name,version):
    choices=[]
    if name in ('torch','torchvision'):
        index=f'https://download.pytorch.org/whl/cu121/{name}/'
        links=Links()
        links.feed(fetch(index).decode())
        for href in links.urls:
            url=urljoin(index,href)
            parts=urlsplit(url)
            choices.append((unquote(parts.path.rsplit('/',1)[-1]),url.split('#')[0],
                            parse_qs(parts.fragment).get('sha256',[''])[0]))
    else:
        data=json.loads(fetch(f'https://pypi.org/pypi/{name}/{version}/json'))
        choices=[(v['filename'],v['url'],v['digests']['sha256']) for v in data['urls']]
    compatible=[]
    for fn,url,digest in choices:
        if not fn.endswith('.whl') or not re.fullmatch('[0-9a-f]{64}',digest):
            continue
        n,v,_,tags=parse_wheel_filename(fn)
        ranks=[TAGS[t] for t in tags if t in TAGS]
        if n==name and str(v)==version and ranks:
            compatible.append((min(ranks),fn,url,digest))
    if not compatible:
        raise ValueError(f'No compatible hash-published wheel for {name}=={version}')
    _,fn,url,digest=min(compatible)
    return fn,url,digest


def cache_index():
    paths={}
    roots=[Path.home()/'AppData/Local/pip/cache',Path(os.environ.get('LOCALAPPDATA','.'))/'pip/cache']
    for root in set(roots):
        if not root.is_dir():
            continue
        for path in root.rglob('*'):
            if path.suffix not in ('.body','.whl'):
                continue
            try:
                with zipfile.ZipFile(path) as z:
                    mp=next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
                    m=email.message_from_bytes(z.read(mp))
                    paths.setdefault((canonicalize_name(m['Name']),m['Version']),[]).append(path)
            except (OSError,zipfile.BadZipFile,StopIteration):
                continue
    return paths


def ranged_torch(url,path,digest):
    def request(start,end):
        return urllib.request.urlopen(urllib.request.Request(url,headers={
            'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'}),timeout=120)
    for attempt in range(12):
        try:
            with request(0,65535) as response:
                size_header=re.fullmatch(r'bytes 0-65535/(\d+)',response.headers.get('Content-Range',''))
                if response.status!=206 or not size_header:
                    raise OSError('Expected an HTTP range-capable PyTorch mirror')
                total=int(size_header[1])
                break
        except (HTTPException,OSError):
            if attempt==11:
                raise
            time.sleep(min(10,attempt+1))
    width=4*1024*1024
    folder=path.parent/('.ranges-'+digest[:16])
    folder.mkdir(exist_ok=True)
    previous=path.with_suffix('.part')
    if previous.exists():
        with previous.open('rb') as f:
            for start in range(0,min(previous.stat().st_size,total),width):
                data=f.read(width)
                target=folder/str(start)
                if not target.exists():
                    target.write_bytes(data)
    def block(start):
        end=min(total,start+width)-1
        target=folder/str(start)
        for attempt in range(12):
            offset=start+(target.stat().st_size if target.exists() else 0)
            if offset==end+1:
                return target
            if offset>end:
                raise ValueError('Oversized partial range')
            try:
                with request(offset,end) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {offset}-{end}/{total}':
                        raise OSError('Wrong range returned')
                    with target.open('ab') as f:
                        while chunk:=r.read(256*1024):
                            f.write(chunk)
                if target.stat().st_size==end-start+1:
                    return target
                raise OSError('Truncated range')
            except (OSError,HTTPException) as exc:
                print(f'Range {offset}: {exc}; retry {attempt+1}',flush=True)
                if attempt==11:
                    raise
                time.sleep(min(20,2**attempt))
    with ThreadPoolExecutor(max_workers=6) as pool:
        parts=list(pool.map(block,range(0,total,width)))
    tmp=path.with_suffix('.assembling')
    with tmp.open('wb') as f:
        for part in parts:
            with part.open('rb') as src:
                shutil.copyfileobj(src,f,1024*1024)
    if sha(tmp)!=digest:
        raise ValueError('Assembled torch wheel failed its official SHA-256')
    tmp.replace(path)
    for part in parts:
        part.unlink()
    folder.rmdir()


def download(url,path,digest):
    if path.name.startswith('torch-'):
        ranged_torch(url,path,digest)
        return
    partial=path.with_suffix('.part')
    total=None
    for attempt in range(12):
        offset=partial.stat().st_size if partial.exists() else 0
        if offset and sha(partial)==digest:
            partial.replace(path)
            return
        print(f'HTTPS {path.name} from byte {offset:,} (attempt {attempt+1})',flush=True)
        try:
            headers={'Accept-Encoding':'identity'}
            if offset:
                headers['Range']=f'bytes={offset}-'
            with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=180) as r:
                if r.status==206:
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                    if not match or int(match[1])!=offset:
                        raise OSError('Server returned a different byte range')
                    total=int(match[3])
                elif r.status==200:
                    offset=0
                    total=int(r.headers.get('Content-Length','0')) or None
                else:
                    raise OSError(f'Unexpected HTTP status {r.status}')
                with partial.open('ab' if offset else 'wb') as f:
                    while chunk:=r.read(1024*1024):
                        f.write(chunk)
            if total and partial.stat().st_size!=total:
                raise OSError('Incomplete body; retaining partial')
            if sha(partial)!=digest:
                partial.rename(partial.with_suffix(f'.bad-{time.time_ns()}'))
                raise OSError('SHA-256 mismatch; retained failed artifact separately')
            partial.replace(path)
            return
        except (OSError,EOFError,HTTPException) as exc:
            print(str(exc),flush=True)
            if attempt==11:
                raise
            time.sleep(min(30,2**attempt))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--prefetch-dependencies',action='store_true',help='Stage the remaining wheels during a separate torch transfer')
    args=p.parse_args()
    if sys.version_info[:2]!=(3,11) or sysconfig.get_platform()!='win-amd64':
        raise ValueError('Build under Windows x64 CPython 3.11')
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    cache=cache_index()
    locked=closure()
    inventory={}
    lines=[]
    origins={}
    for name in sorted(locked,key=lambda n:(n!='torch',n!='torchvision',n)):
        if args.prefetch_dependencies and name=='torch':
            continue
        ver=locked[name]
        fn,url,digest=artifact(name,ver)
        path=out/fn
        if path.exists() and sha(path)==digest:
            method='already staged'
        else:
            cached=next((c for c in cache.get((name,ver),[]) if sha(c)==digest),None)
            if cached:
                temporary=path.with_suffix('.copy')
                shutil.copyfile(cached,temporary)
                if sha(temporary)!=digest:
                    raise ValueError('Cache changed during copy')
                temporary.replace(path)
                method='pip cache'
            else:
                download(url,path,digest)
                method='official HTTPS'
        inventory[fn]=digest
        origins[fn]=dict(method=method,url=url,bytes=path.stat().st_size)
        lines.append(f'{name}=={ver} --hash=sha256:{digest}')
        print(method,fn,flush=True)
    if args.prefetch_dependencies:
        return
    lock=out/'requirements.lock'
    lock.write_text('\n'.join(lines)+'\n',encoding='ascii')
    inventory[lock.name]=sha(lock)
    (out/'sources.json').write_text(json.dumps(origins,indent=2))
    inventory['sources.json']=sha(out/'sources.json')
    (out/'SHA256.json').write_text(json.dumps(inventory,indent=2))
    print('Verified wheel count:',len(lines),flush=True)


if __name__=='__main__':
    main()
