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
from backend.services import seed,search,simulate,image_payload,weather,export_rows,validate,build_env_vector
from backend.treatment import recommend_management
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
    db.execute(select(1))
    engines=gateway.engine_status()
    return {
        'service': 'phytosim-fieldwork',
        'database': engine.dialect.name,
        'status': 'ready',
        'inference': 'enabled' if engines['cvddm']['available'] else 'disabled',
        'llm': 'enabled' if engines['akm']['available'] else 'disabled',
        'akm_available': bool(engines['akm']['available']),
        'engines': engines,
        'time': now(),
    }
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
def catalog(db=DB):
    crop_list=list(db.scalars(select(crops.c.name).order_by(crops.c.name)))
    disease_list=list(db.execute(select(diseases).order_by(diseases.c.crop,diseases.c.name)).mappings())
    return {
        'crops':crop_list,
        'diseases':disease_list,
        'coverage':{
            'catalog_crops':len(crop_list),
            'catalog_pairs':len(disease_list),
            'vision_trained_classes':108,
            'untrained_catalog_pairs':max(0,len(disease_list)-108),
            'note':'PaperCVDDM vision model is trained on 108 (crop, disease) classes across 13 crops; remaining catalog pairs are supported in deterministic knowledge and treatment retrieval.',
        },
    }
@app.get('/api/history')
def history(limit:int=Query(50,ge=1,le=500),offset:int=Query(0,ge=0),db=DB,u=U):
    t=records['risk_assessments']
    rows=list(db.execute(select(t).where(t.c.owner==u['id']).order_by(t.c.created.desc(),t.c.id).limit(limit).offset(offset)).mappings())
    return {'items':rows,'count':len(rows)}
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
def _chat_context(db,i:str,m:Message,u):
    owned(db,'conversations',i,u)
    diag_ctx=None
    if m.attachment:
        scan_row=owned(db,'scans',m.attachment,u)
        ra=db.execute(select(records['risk_assessments']).where(records['risk_assessments'].c.owner==u['id']).order_by(records['risk_assessments'].c.created.desc()).limit(20)).mappings().all()
        for r in ra:
            p=r['payload'] or {}
            if p.get('scan_id')==m.attachment:
                diag_ctx=p;break
        if diag_ctx is None:
            sp=scan_row['payload'] or {}
            diag_ctx={'vision':{'crop':sp.get('crop'),'disease':sp.get('disease'),'confidence':sp.get('confidence'),'severity_stage':sp.get('severity')}}
    hist_rows=db.execute(select(records['messages']).where(records['messages'].c.owner==u['id'],records['messages'].c.parent_id==i).order_by(records['messages'].c.created.desc()).limit(4)).mappings().all()
    history=[]
    for hr in reversed(hist_rows):
        hp=hr['payload'] or {}
        if hp.get('query'):history.append({'role':'user','content':str(hp['query'])})
        if hp.get('answer'):history.append({'role':'assistant','content':str(hp['answer'])})
    return diag_ctx,history

@app.post('/api/chat/{i}')
def chat(i:str,m:Message,db=DB,u=U):
    from backend.akm_engine import generate_answer
    diag_ctx,history=_chat_context(db,i,m,u)
    res=generate_answer(m.text,diagnosis_context=diag_ctx,history=history)
    cites=res['citations']
    msg=add(db,'messages',u['id'],m.text[:160],{'query':m.text,'answer':res['answer'],'mode':res['mode'],'model':res['model'],'llm_used':res['llm_used'],'profile':res['profile'],'latency_ms':res['latency_ms'],'references':cites,'evidence_packet':res['evidence_packet'],'attachment':m.attachment},i)
    for r in cites:add(db,'citations',u['id'],r['title'],r,msg['id'])
    return msg

@app.post('/api/chat/{i}/stream')
def chat_stream(i:str,m:Message,db=DB,u=U):
    from fastapi.responses import StreamingResponse
    from backend.akm_engine import stream_answer
    diag_ctx,history=_chat_context(db,i,m,u)
    def _gen():
        final=None
        for ev in stream_answer(m.text,diagnosis_context=diag_ctx,history=history):
            if ev['type']=='done':
                final=ev
                msg=add(db,'messages',u['id'],m.text[:160],{'query':m.text,'answer':ev['answer'],'mode':f"Hybrid KG + {ev['model']}" if ev['llm_used'] else 'Hybrid KG (Non-LLM Fallback)','model':ev['model'],'llm_used':ev['llm_used'],'references':ev['citations'],'evidence_packet':ev['evidence_packet'],'attachment':m.attachment},i)
                for r in ev['citations']:add(db,'citations',u['id'],r['title'],r,msg['id'])
                ev['message_id']=msg['id']
            yield f"data: {json.dumps(ev)}\n\n"
    return StreamingResponse(_gen(),media_type='text/event-stream')
@app.get('/api/contracts')
def contracts():return gateway.contracts
@app.post('/api/gateway',response_model=gateway.Result)
def infer(a:gateway.Request,db=DB,u=U):
    if set(gateway.contracts[a.component][0])-a.inputs.keys():raise HTTPException(422,'Missing component inputs')
    from backend.contracts import schemas
    from pydantic import ValidationError
    try:schemas[a.component][0].model_validate(a.inputs)
    except ValidationError as e:raise HTTPException(422,str(e))
    req=a
    if a.component in ('CVDDM','MCCE'):
        scan_row=owned(db,'scans',a.inputs['image_id'],u)
        if gateway.TORCH_AVAILABLE:
            enriched=dict(a.inputs)
            if a.component=='CVDDM':
                enriched['_image_path']=str(DATA/'images'/u['id']/(scan_row['payload']['sha256']+'.jpg'))
            elif a.component=='MCCE':
                if not enriched.get('crop') and scan_row['payload'].get('crop'):enriched['crop']=scan_row['payload']['crop']
                if not enriched.get('disease') and scan_row['payload'].get('disease'):enriched['disease']=scan_row['payload']['disease']
            req=gateway.Request(schema_version=a.schema_version,component=a.component,inputs=enriched)
    result=gateway.registry[a.component].infer(req)
    if result.status=='complete':schemas[a.component][1].model_validate(result.outputs)
    return result

def _resolve_field_id(db,u,field_id:str|None,crop_hint:str|None=None)->str:
    if field_id:
        owned(db,'fields',field_id,u)
        return field_id
    existing=db.execute(select(records['fields'].c.id).where(records['fields'].c.owner==u['id']).limit(1)).scalar()
    if existing:return existing
    farm_row=add(db,'farms',u['id'],'Default Farm',{})
    has_crop=bool(crop_hint and db.execute(select(crops).where(crops.c.name==crop_hint)).first())
    field_row=add(db,'fields',u['id'],'Default Field',{'crop':crop_hint} if has_crop else {},farm_row['id'])
    return field_row['id']

@app.post('/api/pipeline/diagnose')
async def pipeline_diagnose(req:Request,db=DB,u=U):
    from PIL import Image
    t_total=time.perf_counter()
    ctype=(req.headers.get('content-type') or '').lower()
    file_obj=None
    scan_id=None
    field_id=None
    crop_box=None
    days_raw=14
    fetch_weather=False
    env_dict:dict|None=None

    if 'application/json' in ctype:
        try:body=await req.json()
        except Exception:raise HTTPException(422,'Invalid JSON body')
        if not isinstance(body,dict):raise HTTPException(422,'Expected JSON object')
        scan_id=body.get('scan_id')
        field_id=body.get('field_id')
        crop_box=body.get('crop_box') or body.get('crop')
        days_raw=body.get('days',14)
        fetch_weather=bool(body.get('fetch_weather',False))
        raw_env=body.get('env')
        if raw_env is not None and not isinstance(raw_env,dict):raise HTTPException(422,'env must be a JSON object')
        env_dict=raw_env
    else:
        form=await req.form()
        maybe_file=form.get('file')
        if hasattr(maybe_file,'read'):file_obj=maybe_file
        scan_id=form.get('scan_id') or None
        field_id=form.get('field_id') or None
        crop_box=form.get('crop_box') or form.get('crop') or None
        days_raw=form.get('days',14)
        fw_raw=form.get('fetch_weather',False)
        fetch_weather=str(fw_raw).strip().lower() in ('1','true','yes','on') if isinstance(fw_raw,str) else bool(fw_raw)
        env_raw=form.get('env')
        if env_raw:
            try:parsed_env=json.loads(env_raw) if isinstance(env_raw,str) else env_raw
            except Exception:raise HTTPException(422,'Invalid env JSON')
            if not isinstance(parsed_env,dict):raise HTTPException(422,'env must be a JSON object')
            env_dict=parsed_env
        else:
            env_keys=('temperature_c','temperature_C','humidity_pct','rainfall_mm_24h','rain_mm','soil_moisture_vwc_pct','moisture_pct','ph','pH','n_mg_kg','N_mg_kg','p_mg_kg','P_mg_kg','k_mg_kg','K_mg_kg','region','season','lat','lon')
            collected={k:form.get(k) for k in env_keys if form.get(k) not in (None,'')}
            env_dict=collected or None

    if isinstance(days_raw,bool):raise HTTPException(422,'days must be an integer between 1 and 365')
    try:days=int(days_raw)
    except (TypeError,ValueError):raise HTTPException(422,'days must be an integer between 1 and 365')
    if not 1<=days<=365:raise HTTPException(422,'days must be between 1 and 365')

    env_vector=build_env_vector(env_dict,fetch_weather=fetch_weather)

    if not gateway.TORCH_AVAILABLE:
        raise HTTPException(503,'Vision inference unavailable: PyTorch runtime not installed')
    if not gateway.get_checkpoint_path().exists():
        raise HTTPException(503,'Vision inference unavailable: CVDDM checkpoint not found')

    if field_id:
        owned(db,'fields',field_id,u)

    image_info:dict
    filename_title='Image'
    is_new_upload=False
    if file_obj is not None:
        raw=await file_obj.read(10*1024**2+1)
        data,image_info=image_payload(raw,crop_box)
        folder=DATA/'images'/u['id']
        folder.mkdir(parents=True,exist_ok=True)
        img_path=folder/(image_info['sha256']+'.jpg')
        image_info['duplicate']=img_path.exists()
        if not img_path.exists():img_path.write_bytes(data)
        filename_title=Path(getattr(file_obj,'filename',None) or 'Image').name[:200]
        is_new_upload=True
    elif scan_id:
        scan_row=owned(db,'scans',str(scan_id),u)
        image_info=dict(scan_row['payload'])
        img_path=DATA/'images'/u['id']/(image_info['sha256']+'.jpg')
        if not img_path.exists():raise HTTPException(404,'Scan image file unavailable')
        filename_title=scan_row['title']
    else:
        raise HTTPException(422,'Provide either an image file or a scan_id')

    t_cv=time.perf_counter()
    try:
        with Image.open(img_path) as im:
            cvddm_raw=gateway.run_cvddm_image(im)
    except (OSError,ValueError,TypeError) as exc:
        raise HTTPException(422,f'Invalid or unreadable image: {exc}')
    cv_ms=round((time.perf_counter()-t_cv)*1000,2)

    t_mc=time.perf_counter()
    mcce_out=gateway.run_mcce_analysis(
        crop=cvddm_raw['crop'],
        disease=cvddm_raw['disease'],
        disease_logits=cvddm_raw['disease_logits'],
        visual_latent=cvddm_raw['latent'],
        env_values=env_vector['values'],
        region=env_vector['region'],
        season=env_vector['season'],
        classes=gateway.get_cvddm_predictor().classes,
    )
    mc_ms=round((time.perf_counter()-t_mc)*1000,2)

    reliable=cvddm_raw.get('severity_reliable') is True and not cvddm_raw['abstained']
    note=None if reliable else cvddm_raw.get('severity_note') or 'Severity unavailable'
    mcce_out.update(severity_reliable=reliable, severity_note=note, severity_used=False)
    t_tr=time.perf_counter()
    sev_idx=int(cvddm_raw['severity_level']) if 'severity_level' in cvddm_raw else int(round(float(cvddm_raw['severity_fraction'])*4))
    treatment_out=recommend_management(
        crop=cvddm_raw['crop'],
        disease=cvddm_raw['disease'],
        severity_stage=sev_idx if reliable else None,
        env=env_vector,
        db=db,
    )
    tr_ms=round((time.perf_counter()-t_tr)*1000,2)

    t_dp=time.perf_counter()
    clean_env={k:float(v) for k,v in env_vector['values'].items() if v is not None}
    dpsm_out=gateway.run_dpsm_simulation(
        initial_stage_probs=[float(x) for x in cvddm_raw['severity_stage_probs']],
        days=days,
        env_values=clean_env or None,
    ) if reliable else {
        'status':'withheld', 'days':days, 'initial_expected_severity':None,
        'scenarios':{}, 'scenario_comparisons':{}, 'fallback_used':False,
        'limitations_disclaimer':'Forecast withheld. '+note,
    }
    dpsm_out.update(severity_reliable=reliable, severity_note=note)
    dp_ms=round((time.perf_counter()-t_dp)*1000,2)

    vision_summary={
        'crop':cvddm_raw['crop'],
        'disease':cvddm_raw['disease'],
        'confidence':round(float(cvddm_raw['confidence']),6),
        'top2_margin':round(float(cvddm_raw['top2_margin']),6),
        'abstained':bool(cvddm_raw['abstained']),
        'uncertainty_reason':cvddm_raw.get('uncertainty_reason'),
        'top3':cvddm_raw['top3'],
        'severity_stage':cvddm_raw['severity_stage'],
        'severity_grade':str(cvddm_raw['severity_grade']),
        'severity_level':sev_idx,
        'severity_source':cvddm_raw.get('severity_source','unknown'),
        'severity_reliable':reliable,
        'severity_note':note,
        'severity_fraction':round(float(cvddm_raw['severity_fraction']),6),
        'severity_stage_probs':[round(float(x),6) for x in cvddm_raw['severity_stage_probs']],
        'used_environment':bool(cvddm_raw.get('used_environment',False)),
        'checkpoint':cvddm_raw.get('checkpoint'),
        'note':cvddm_raw.get('note'),
    }

    resolved_field=_resolve_field_id(db,u,field_id,cvddm_raw['crop'])
    image_info['diagnosis']=f"{cvddm_raw['crop']} - {cvddm_raw['disease']}"
    image_info['crop']=cvddm_raw['crop']
    image_info['disease']=cvddm_raw['disease']
    image_info['confidence']=vision_summary['confidence']
    image_info.update(severity_reliable=reliable, severity_note=note)
    image_info['severity']=cvddm_raw['severity_stage'] if reliable else 'Unverified'
    image_info['severity_grade']=vision_summary['severity_grade'] if reliable else None
    image_info['abstained']=vision_summary['abstained']
    image_info['pipeline_version']='1.0'

    if is_new_upload:
        scan_record=add(db,'scans',u['id'],filename_title,image_info,resolved_field)
        add(db,'uploaded_images',u['id'],scan_record['title'],image_info,scan_record['id'])
        saved_scan_id=scan_record['id']
    else:
        t_scans=records['scans']
        db.execute(update(t_scans).where(t_scans.c.id==str(scan_id),t_scans.c.owner==u['id']).values(payload=image_info))
        saved_scan_id=str(scan_id)

    diag_title=f"{cvddm_raw['crop']}: {cvddm_raw['disease']} ({image_info['severity']})"
    diag_payload={
        'scan_id':saved_scan_id,
        'pipeline_version':'1.0',
        'llm_used':False,
        'vision':vision_summary,
        'environment':env_vector,
        'mcce':{
            'severity_used':False, 'severity_reliable':reliable, 'severity_note':note,
            'causal_posteriors':mcce_out['causal_posteriors'],
            'top_factors':mcce_out['top_factors'],
            'uncertainty_entropy':mcce_out['uncertainty_entropy'],
            'environmental_risk':mcce_out['environmental_risk'],
            'explanation':mcce_out['explanation'],
        },
        'treatment':{
            'status':treatment_out['status'],
            'summary':treatment_out['management']['summary'],
            'citation_count':len(treatment_out['citations']),
            'dosages_generated':treatment_out['dosage_policy']['dosages_generated'],
        },
        'dpsm':{
            'status':dpsm_out.get('status','complete'), 'severity_reliable':reliable, 'severity_note':note,
            'days':dpsm_out['days'],
            'recommended_mode':dpsm_out.get('recommended_mode'),
            'fallback_used':dpsm_out.get('fallback_used'),
            'initial_expected_severity':dpsm_out['initial_expected_severity'],
            'scenario_comparisons':dpsm_out['scenario_comparisons'],
        },
    }
    diag_record=add(db,'risk_assessments',u['id'],diag_title[:220],diag_payload,resolved_field)
    audit(db,u,'Completed pipeline diagnosis')

    total_ms=round((time.perf_counter()-t_total)*1000,2)
    return {
        'pipeline_version':'1.0',
        'llm_used':False,
        'akm':{'available':False,'status':'unavailable'},
        'scan_id':saved_scan_id,
        'field_id':resolved_field,
        'diagnosis_record_id':diag_record['id'],
        'timings_ms':{'cvddm':cv_ms,'mcce':mc_ms,'treatment':tr_ms,'dpsm':dp_ms,'total':total_ms},
        'image':image_info,
        'environment':env_vector,
        'vision':vision_summary,
        'mcce':mcce_out,
        'treatment':treatment_out,
        'dpsm':dpsm_out,
    }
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


