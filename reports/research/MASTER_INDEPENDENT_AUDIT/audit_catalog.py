import os,csv,json,re,time,hashlib
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone
from docx import Document
import fitz
from audit_measure import R,O,table,out
os.chdir(R)
sums=defaultdict(lambda:[0,0]);outside=[]
for parent in [Path.home()/'Desktop',Path.home()/'Downloads',Path.home()/'Documents',Path('C:/')]:
    if parent.exists():
        for p in parent.iterdir():
            if re.search('phyto.?sim|plant.disease.(paper|research|erp)|^dino$|^akm[-_]',p.name,re.I) and p!=R:outside.append(p)
def walk(d):
    try:
        with os.scandir(d) as it:
            for e in it:
                p=Path(e.path)
                if p==O or e.name.lower() in {'.env','.aws','credentials','.ssh'}:continue
                try:
                    st=e.stat(follow_symlinks=False)
                    if getattr(st,'st_file_attributes',0)&1024:continue
                    if e.is_dir(follow_symlinks=False):yield from walk(p)
                    elif e.is_file(follow_symlinks=False):yield p,st
                except OSError:continue
    except OSError: return
with (O/'COMPLETE_PROJECT_INVENTORY.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['absolute_path','logical_bytes','modified_utc','purpose','experiment_or_collection','dependency_context'])
    for base in [R]+outside:
        it=walk(base) if base.is_dir() else [(base,base.stat())]
        for p,st in it:
            rel=p.relative_to(R).parts if p.is_relative_to(R) else ('external',p.name)
            run='/'.join(rel[:2]);purpose={'runs':'run artifact','data':'dataset or data index','src':'implementation','scripts':'executable workflow','tests':'test','app':'application','configs':'configuration','.venv':'runtime dependency','external':'research material','reports':'prior analysis'}.get(rel[0],'project support')
            if len(rel)>=4 and rel[0]=='data':
                k='/'.join(rel[:4] if rel[1] in ('raw','staged') else rel[:3]);sums[k][0]+=1;sums[k][1]+=st.st_size
            w.writerow([p,st.st_size,datetime.fromtimestamp(st.st_mtime,timezone.utc).isoformat(timespec='seconds'),purpose,run,'see requirements / source imports' if p.suffix=='.py' else 'see manifest or producing workflow'])
out('collection-sizes.json',dict(sums))
raw=json.load(open('data/manifests/raw_sources.json',encoding='utf8'))
ds=[]
for k,v in raw.items():
    if not isinstance(v,dict):continue
    ds.append([k,'provenance registry',str(v.get('repo_url') or v.get('url') or v.get('doi') or v.get('dataset_id') or v.get('api_url') or ''),v.get('license'),str(v.get('crops','')),None,None,'data/manifests/raw_sources.json',json.dumps(v,ensure_ascii=False)[:1800]])
for k,(n,size) in sorted(sums.items()):ds.append([k,'physical collection','','','',n,size,k,'Logical bytes, includes source archives and extracted copies where present'])
for p in Path('data/manifests').glob('*discovery*.json'):
    data=json.loads(p.read_text(encoding='utf-8-sig'))
    def descend(x,route):
        if isinstance(x,dict):
            if any(k in x for k in ('doi','url','download_url','repo_url','html_url','dataset_id')):
                ds.append([x.get('title',x.get('name',route)),'considered candidate',x.get('doi',x.get('url',x.get('download_url',x.get('repo_url',x.get('html_url',''))))),x.get('license',''),x.get('crop',''),None,x.get('size_bytes'),str(p),route])
            for k,v in x.items():descend(v,route+'/'+str(k))
        elif isinstance(x,list):
            for i,v in enumerate(x):descend(v,route+'/'+str(i))
    descend(data,'')
table('DATASET_INVENTORY.csv',['dataset','basis','source_url_or_identifier','declared_license','crop','file_count','logical_bytes','evidence','notes'],ds)
papers=[]
for p in outside:
    if p.suffix=='.docx':
        d=Document(p)
        for i,para in enumerate(d.paragraphs,1):
            if para.text.strip():papers.append([str(p),f'paragraph {i}',para.text])
        for i,t in enumerate(d.tables,1):
            for j,row in enumerate(t.rows,1):papers.append([str(p),f'table {i} row {j}',' | '.join(c.text for c in row.cells)])
    elif p.suffix=='.pdf':
        with fitz.open(p) as pdf:
            for i,page in enumerate(pdf,1):papers.append([str(p),f'page {i}',page.get_text()])
table('manuscript-extracts.csv',['version','locator','text'],papers)
out('paper-sources.json',[dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in outside if p.is_file() and p.suffix in ('.pdf','.docx')])
