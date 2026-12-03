import hashlib,hmac,secrets,time,json,logging,re
from collections import defaultdict,deque
from contextlib import asynccontextmanager
from urllib.parse import urlparse
from fastapi import FastAPI,Depends,Request,HTTPException,Response,UploadFile,File,Query
from fastapi.responses import JSONResponse,FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from sqlalchemy import select,delete,update,func
from sqlalchemy.exc import IntegrityError
from alembic.config import Config as MigrationConfig
from alembic import command
from backend.db import *
from backend.services import seed,search,simulate,image_payload,weather,export_rows,validate
from backend import gateway,reports,aggregates
@asynccontextmanager
async def lifespan(app):
    cfg=MigrationConfig(str(ROOT/'alembic.ini'));cfg.set_main_option('script_location',str(ROOT/'migrations'));command.upgrade(cfg,'head');seed();worker=reports.start()
    try:yield
    finally:reports.stop.set();worker.join(timeout=5);engine.dispose()
app=FastAPI(title='PhytoSim Fieldwork',version='1.0',lifespan=lifespan)
DB=Depends(session)
hits=defaultdict(deque)
acct_hits=defaultdict(deque)
CSP="default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
def add_headers(res,path):
    res.headers['X-Content-Type-Options']='nosniff';res.headers['Referrer-Policy']='same-origin';res.headers['X-Frame-Options']='DENY';res.headers['Content-Security-Policy']=CSP
    if path.startswith('/api/'):res.headers['Cache-Control']='no-store'
    return res
@app.middleware('http')
async def guard(req,call):
    if req.url.path.startswith('/api/'):
        if req.headers.get('transfer-encoding') and 'content-length' not in req.headers:return add_headers(JSONResponse({'detail':'A fixed content length is required'},411),req.url.path)
        origin=req.headers.get('origin')
        if req.method not in ('GET','HEAD') and origin:
            parsed=urlparse(origin);expected_scheme=req.headers.get('x-forwarded-proto',req.url.scheme).split(',')[0].strip()
            if parsed.scheme!=expected_scheme or parsed.netloc!=req.headers.get('host'):return add_headers(JSONResponse({'detail':'Cross-origin write rejected'},403),req.url.path)
        if (not req.headers.get('content-length','0').isdigit() or int(req.headers.get('content-length','0'))>11*1024**2):return add_headers(JSONResponse({'detail':'Upload limit exceeded'},413),req.url.path)
        key=(req.client.host if req.client else '',req.url.path.startswith('/api/auth/'));queue=hits[key];t=time.monotonic()
        while queue and t-queue[0]>60:queue.popleft()
        if len(queue)>=(40 if key[1] else 400):return add_headers(JSONResponse({'detail':'Please retry in one minute'},429),req.url.path)
        queue.append(t)
    res=await call(req)
    logging.getLogger('uvicorn.error').info(json.dumps({'path':req.url.path,'status':res.status_code,'method':req.method}))
    return add_headers(res,req.url.path)
@app.exception_handler(Exception)
async def unexpected(req:Request,exc:Exception):
    incident=uid()
    logging.getLogger('uvicorn.error').exception('Request failure '+incident,exc_info=exc)
    return JSONResponse({'detail':'Internal error','incident':incident},500)
def digest(x):return hashlib.sha256(x.encode()).hexdigest()
def password(p,salt=None):
    s=salt or secrets.token_hex(16)
    return s+':'+hashlib.scrypt(p.encode(),salt=s.encode(),n=16384,r=8,p=1).hex()
DUMMY_SALT='0'*32
DUMMY_HASH=password('phytosim-constant-time-dummy',DUMMY_SALT)
class Auth(BaseModel):
    email:str=Field(max_length=254,pattern=r'^[^ @]+@[^ @]+\.[^ @]+$')
    password:str=Field(min_length=10,max_length=128)
    name:str=Field('',max_length=100)
    recovery:str=Field('',max_length=150)
def user(req:Request,db=DB):
    row=db.execute(select(users).join(sessions,users.c.id==sessions.c.owner).where(sessions.c.token==digest(req.cookies.get('phyto','')),sessions.c.expires>int(time.time()))).mappings().first()
    if not row:raise HTTPException(401,'Sign in to open your workspace')
    return {k:row[k] for k in ('id','name','email','role')}
U=Depends(user)
def login_cookie(db,res,who):
    token=secrets.token_urlsafe(36);db.execute(sessions.insert().values(token=digest(token),owner=who,expires=int(time.time())+86400));res.set_cookie('phyto',token,max_age=86400,httponly=True,samesite='strict',secure=os.getenv('PHYTO_HTTPS')=='1')
@app.post('/api/auth/{action}')
def auth(action:str,a:Auth,res:Response,db=DB):
    email=a.email.strip().lower()
    if action in ('login','recover'):
        aq=acct_hits[email];now_t=time.monotonic()
        while aq and now_t-aq[0]>60:aq.popleft()
        if len(aq)>=15:raise HTTPException(429,'Please retry in one minute')
    row=db.execute(select(users).where(users.c.email==email)).mappings().first()
    if action=='register':
        pw_hash=password(a.password)
        if row:return {'recovery_key':secrets.token_urlsafe(28)}
        who=uid();recovery=secrets.token_urlsafe(28)
        try:db.execute(users.insert().values(id=who,email=email,name=a.name.strip() or email.split('@')[0],password=pw_hash,recovery=digest(recovery),role='researcher'))
        except IntegrityError:return {'recovery_key':secrets.token_urlsafe(28)}
        login_cookie(db,res,who);return {'recovery_key':recovery}
    if action=='recover':
        ok=hmac.compare_digest(row['recovery'] if row else DUMMY_HASH.split(':')[1],digest(a.recovery))
        pw_hash=password(a.password)
        if row and ok:
            acct_hits[email].clear();recovery=secrets.token_urlsafe(28)
            db.execute(update(users).where(users.c.id==row['id']).values(password=pw_hash,recovery=digest(recovery)))
            db.execute(delete(sessions).where(sessions.c.owner==row['id']));return {'recovery_key':recovery}
        acct_hits[email].append(time.monotonic());raise HTTPException(401,'Invalid credentials')
    if action=='login':
        stored=row['password'] if row else DUMMY_HASH
        candidate=password(a.password,stored.split(':')[0])
        if row and hmac.compare_digest(stored,candidate):
            acct_hits[email].clear();login_cookie(db,res,row['id']);return {'ok':True}
        acct_hits[email].append(time.monotonic());raise HTTPException(401,'Invalid credentials')
    raise HTTPException(401,'Invalid credentials')
@app.get('/api/me')
def me(u=U):return u
@app.post('/api/logout')
def logout(req:Request,res:Response,db=DB):
    db.execute(delete(sessions).where(sessions.c.token==digest(req.cookies.get('phyto',''))));res.delete_cookie('phyto');return {'ok':True}
@app.get('/api/health')
def health(db=DB):
    db.execute(select(1));return {'service':'phytosim-fieldwork','database':engine.dialect.name,'status':'ready','inference':'disabled','time':now()}
def table(k):
    if k not in records:raise HTTPException(404,'Unknown collection')
    return records[k]
def owned(db,k,i,u):
    t=table(k);r=db.execute(select(t).where(t.c.id==i,t.c.owner==u['id'])).mappings().first()
    if not r:raise HTTPException(404,'Record unavailable')
    return r
def audit(db,u,action):add(db,'audit_logs',u['id'],action,{})
class Record(BaseModel):
    title:str=Field(min_length=1,max_length=220)
    payload:dict=Field(default_factory=dict)
    parent_id:str|None=None
managed={'reports','audit_logs','uploaded_images','simulation_results','messages','citations','model_configurations','scans'}
def write(db,k,a,u,i=None):
    t=table(k)
    if k in managed:raise HTTPException(403,'Use the dedicated workflow')
    if i:owned(db,k,i,u)
    if parents[k]:owned(db,parents[k],a.parent_id,u)
    p=validate(k,a.payload)
    if k=='fields' and p.get('crop') and not db.execute(select(crops).where(crops.c.name==p['crop'])).first():raise HTTPException(422,'Unknown crop')
    if i:
        vals=dict(title=a.title,payload=p)
        if parents[k]:vals['parent_id']=a.parent_id
        db.execute(update(t).where(t.c.id==i).values(**vals));r=dict(owned(db,k,i,u))
    else:r=add(db,k,u['id'],a.title,p,a.parent_id)
    if k=='scenarios':
        s=records['simulation_results'];db.execute(delete(s).where(s.c.parent_id==r['id']));add(db,'simulation_results',u['id'],a.title,simulate(p),r['id'])
    audit(db,u,'Updated '+k if i else 'Created '+k);return r
@app.get('/api/records/{k}')
def listing(k:str,q:str='',parent:str='',limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0),db=DB,u=U):
    t=table(k);stmt=select(t).where(t.c.owner==u['id'])
    if q:stmt=stmt.where(t.c.title.ilike('%'+q+'%'))
    if parent and parents[k]:stmt=stmt.where(t.c.parent_id==parent)
    return list(db.execute(stmt.order_by(t.c.created.desc(),t.c.id).limit(limit).offset(offset)).mappings())
@app.post('/api/records/{k}')
def create(k:str,a:Record,db=DB,u=U):return write(db,k,a,u)
@app.put('/api/records/{k}/{i}')
def edit(k:str,i:str,a:Record,db=DB,u=U):return write(db,k,a,u,i)
@app.delete('/api/records/{k}/{i}')
def remove(k:str,i:str,db=DB,u=U):
    if k in managed:raise HTTPException(403,'Managed records are read only')
    owned(db,k,i,u);db.execute(delete(table(k)).where(table(k).c.id==i));audit(db,u,'Deleted '+k);return {'ok':True}
@app.get('/api/summary')
def summary(db=DB,u=U):
    return {k:db.scalar(select(func.count()).select_from(t).where(t.c.owner==u['id'])) for k,t in records.items()}
@app.get('/api/catalog')
def catalog(db=DB):return {'crops':list(db.scalars(select(crops.c.name).order_by(crops.c.name))),'diseases':list(db.execute(select(diseases).order_by(diseases.c.crop,diseases.c.name)).mappings())}
@app.get('/api/knowledge')
def knowledge(q:str='',crop:str='',db=DB,u=U):return search(db,u['id'],q,crop)
class Document(BaseModel):
    title:str=Field(min_length=1,max_length=220)
    body:str=Field(min_length=1,max_length=30000)
    source:str=Field(min_length=1,max_length=220)
    url:str=Field(pattern='^https?://',max_length=2000)
    crop:str
    topic:str=''
    disease:str=''
    publication:str=''
    license:str=''
@app.post('/api/knowledge')
def document(d:Document,db=DB,u=U):
    if not db.execute(select(crops).where(crops.c.name==d.crop)).first():raise HTTPException(422,'Unknown crop')
    db.execute(docs.insert().values(**d.model_dump(),owner=u['id']));audit(db,u,'Imported reference');return {'ok':True}
@app.get('/api/weather')
def forecast(lat:float=Query(ge=-90,le=90),lon:float=Query(ge=-180,le=180),historical:bool=False,u=U):return weather(lat,lon,historical)
@app.get('/api/research')
def research():return json.loads((ROOT/'resources/benchmark.json').read_bytes())
@app.post('/api/scan/{field}')
async def scan(field:str,file:UploadFile=File(...),crop:str='',db=DB,u=U):
    owned(db,'fields',field,u);raw=await file.read(10*1024**2+1);data,info=image_payload(raw,crop)
    folder=DATA/'images'/u['id'];folder.mkdir(parents=True,exist_ok=True);p=folder/(info['sha256']+'.jpg');info['duplicate']=p.exists()
    if not p.exists():p.write_bytes(data)
    info['diagnosis']='Unavailable';info['severity']='Unavailable';r=add(db,'scans',u['id'],Path(file.filename or 'Image').name[:200],info,field);add(db,'uploaded_images',u['id'],r['title'],info,r['id']);audit(db,u,'Processed image');return r
@app.get('/api/image/{i}')
def image(i:str,db=DB,u=U):
    r=owned(db,'scans',i,u);return FileResponse(DATA/'images'/u['id']/(r['payload']['sha256']+'.jpg'),media_type='image/jpeg')
class Message(BaseModel):
    text:str=Field(min_length=1,max_length=4000)
    attachment:str|None=None
@app.post('/api/chat/{i}')
def chat(i:str,m:Message,db=DB,u=U):
    owned(db,'conversations',i,u)
    if m.attachment:owned(db,'scans',m.attachment,u)
    hits=search(db,u['id'],m.text,limit=5);cites=[{k:r[k] for k in ('id','title','source','url','body')} for r in hits]
    msg=add(db,'messages',u['id'],m.text[:160],{'query':m.text,'mode':'Knowledge search','references':cites,'attachment':m.attachment},i)
    for r in cites:add(db,'citations',u['id'],r['title'],r,msg['id'])
    return msg
@app.get('/api/contracts')
def contracts():return gateway.contracts
@app.post('/api/gateway',response_model=gateway.Result)
def infer(a:gateway.Request,db=DB,u=U):
    if set(gateway.contracts[a.component][0])-a.inputs.keys():raise HTTPException(422,'Missing component inputs')
    from backend.contracts import schemas
    from pydantic import ValidationError
    try:schemas[a.component][0].model_validate(a.inputs)
    except ValidationError as e:raise HTTPException(422,str(e))
    if a.component in ('CVDDM','MCCE'):owned(db,'scans',a.inputs['image_id'],u)
    result=gateway.registry[a.component].infer(a)
    if result.status=='complete':schemas[a.component][1].model_validate(result.outputs)
    return result
@app.post('/api/configuration')
def config(a:gateway.Config,db=DB,u=U):
    if a.endpoint:
        parsed=urlparse(a.endpoint)
        if parsed.scheme not in ('http','https') or parsed.hostname not in ('127.0.0.1','localhost','::1') or parsed.username or parsed.password or parsed.query:raise HTTPException(422,'Use a local endpoint without credentials')
    t=records['model_configurations'];db.execute(delete(t).where(t.c.owner==u['id'],t.c.title==a.component));return add(db,'model_configurations',u['id'],a.component,a.model_dump())
@app.post('/api/configuration/{component}/test')
def probe(component:str,db=DB,u=U):
    t=records['model_configurations'];r=db.execute(select(t).where(t.c.owner==u['id'],t.c.title==component)).mappings().first()
    if not r or not r['payload'].get('endpoint'):return {'status':'disconnected','available':False}
    import httpx
    try:
        res=httpx.get(r['payload']['endpoint'].rstrip('/')+'/health',timeout=2,follow_redirects=False,trust_env=False);res.raise_for_status();body=res.json()
        valid=body.get('component')==component and body.get('schema_version')=='1.0' and body.get('available') is True
        return {'status':'connected' if valid else 'unavailable','available':valid,'inference':'disabled'}
    except (httpx.HTTPError,ValueError,AttributeError):return {'status':'failed','available':False}
@app.get('/api/export/{k}/{fmt}')
def export(k:str,fmt:str,db=DB,u=U):
    if k=='knowledge':rows=search(db,u['id'],limit=100000)
    else:
        if k not in ('research','diagnostics'):table(k)
        rows=aggregates.rows(db,u['id'],k)
    return export_rows(rows,fmt,k)
@app.post('/api/import/{k}')
async def import_csv(k:str,parent:str='',file:UploadFile=File(...),db=DB,u=U):
    import csv,io
    if k not in ('soil','environment','metrics','datasets','experiments'):raise HTTPException(422,'Unsupported import collection')
    raw=await file.read(1000001)
    if len(raw)>1000000:raise HTTPException(413,'CSV too large')
    try:rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    except (UnicodeError,csv.Error):raise HTTPException(422,'Invalid UTF-8 CSV')
    if not rows or len(rows)>2000:raise HTTPException(422,'Expected 1 to 2000 records')
    for r in rows:
        title=r.pop('title','Imported entry');par=r.pop('parent_id',None) or parent
        for k1 in ('id','owner','created'):r.pop(k1,None)
        write(db,k,Record(title=title,payload={a:v for a,v in r.items() if v not in ('',None)},parent_id=par),u)
    return {'imported':len(rows)}
@app.get('/api/admin')
def admin(db=DB,u=U):
    if u['role']!='admin':raise HTTPException(403,'Administrator access required')
    return {'users':list(db.execute(select(users.c.name,users.c.email,users.c.role,users.c.created)).mappings()),'events':list(db.execute(select(records['audit_logs']).order_by(records['audit_logs'].c.created.desc()).limit(100)).mappings())}
@app.put('/api/chat/{i}/{mid}')
def edit_message(i:str,mid:str,m:Message,db=DB,u=U):
    old=owned(db,'messages',mid,u)
    if old['parent_id']!=i:raise HTTPException(404,'Message unavailable')
    new=chat(i,m,db,u);t=records['messages'];db.execute(update(t).where(t.c.id==mid).values(payload=new['payload'],title=new['title']))
    c=records['citations'];db.execute(delete(c).where(c.c.parent_id==mid));db.execute(update(c).where(c.c.parent_id==new['id']).values(parent_id=mid));db.execute(delete(t).where(t.c.id==new['id']));return {'ok':True}
@app.get('/api/chat/{i}/export')
def export_chat(i:str,db=DB,u=U):
    owned(db,'conversations',i,u);t=records['messages'];return export_rows(db.execute(select(t).where(t.c.parent_id==i).order_by(t.c.created)).mappings(),'json','conversation')
@app.post('/api/chat/{i}/events')
def stream_chat(i:str,m:Message,db=DB,u=U):
    from fastapi.responses import StreamingResponse
    result=chat(i,m,db,u);return StreamingResponse(iter(['event: retrieval\ndata: '+json.dumps(result)+'\n\n','event: done\ndata: {}\n\n']),media_type='text/event-stream')
@app.post('/api/jobs/{kind}/{fmt}')
def submit_job(kind:str,fmt:str,db=DB,u=U):
    if kind not in ('farms','fields','environment','soil','scans','treatment_records','simulation_results','research','diagnostics') or fmt not in ('csv','pdf','json'):raise HTTPException(422,'Unknown report or format')
    return add(db,'reports',u['id'],kind+' report',{'collection':kind,'format':fmt,'state':'queued'})
@app.get('/api/jobs/{i}')
def job_file(i:str,db=DB,u=U):
    row=owned(db,'reports',i,u);p=row['payload']
    if p['state']!='ready':raise HTTPException(409,p['state'])
    return FileResponse(DATA/'reports'/(i+'.'+p['format']),filename=p['collection']+'.'+p['format'])
from backend.extra import routes
app.include_router(routes(user))
if (ROOT/'out').exists():app.mount('/',StaticFiles(directory=ROOT/'out',html=True),name='frontend')


