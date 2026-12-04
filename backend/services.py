import csv,hashlib,io,json,math,re
from pathlib import Path
import httpx
from PIL import Image,ImageOps,ImageFilter,ImageStat,UnidentifiedImageError
from fastapi import HTTPException
from sqlalchemy import select,text,or_
from backend.db import *
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer
from xml.sax.saxutils import escape

def seed():
    with Session(engine) as db,db.begin():
        rows=json.loads((ROOT/'resources/references.json').read_text(encoding='utf8'))
        if db.execute(select(crops.c.name).limit(1)).first():
            for r in rows:
                db.execute(docs.update().where(docs.c.id==r['id'],docs.c.owner==None,docs.c.body!=r['body']).values(body=r['body']))
            return
        db.execute(crops.insert(),[dict(name=k) for k in sorted({r['crop'] for r in rows})])
        db.execute(diseases.insert(),[dict(crop=k,name=v) for k,v in sorted({(r['crop'],r['disease']) for r in rows})])
        db.execute(docs.insert(),rows)

def search(db,who,q='',crop='',limit=60):
    stmt=select(docs).where(or_(docs.c.owner==None,docs.c.owner==who))
    if crop:stmt=stmt.where(docs.c.crop==crop)
    words=re.findall(r'\w+',q)[:12]
    if words:
        if engine.dialect.name=='sqlite':
            terms_val=' OR '.join('"'+w+'"' for w in words)
            stmt=stmt.where(docs.c.id.in_(text('SELECT id FROM knowledge_fts WHERE knowledge_fts MATCH :terms').bindparams(terms=terms_val))).order_by(text('(SELECT rank FROM knowledge_fts WHERE knowledge_fts MATCH :terms AND id=knowledge_documents.id LIMIT 1)').bindparams(terms=terms_val))
        else:stmt=stmt.where(text("to_tsvector('english',title || ' ' || body) @@ plainto_tsquery('english',:q)")).params(q=q)
    return list(db.execute(stmt.order_by(docs.c.title).limit(limit)).mappings())

def number(p,key,lo,hi):
    if key not in p:return
    if isinstance(p[key],bool):raise HTTPException(422,f'{key} must be numeric')
    try:
        v=float(p[key])
        if not math.isfinite(v) or not lo<=v<=hi:raise ValueError()
    except (ValueError,TypeError,AssertionError):raise HTTPException(422,f'{key} must be between {lo} and {hi}')
    p[key]=v
def validate(kind,p):
    bounds={'latitude':(-90,90),'longitude':(-180,180),'pH':(0,14),'moisture_pct':(0,100),'humidity_pct':(0,100),'temperature_C':(-100,80),'rain_mm':(0,5000),'wind_kmh':(0,500),'severity_pct':(0,100),'days':(1,365),'initial_pct':(0,100),'rate':(0,1),'intervention_day':(0,365),'reduction_pct':(0,100),'environment_factor':(0,3)}
    for k in ('N_mg_kg','P_mg_kg','K_mg_kg','amount','area_ha'):bounds[k]=(0,1e9)
    for k,b in bounds.items():number(p,k,*b)
    if kind in ('environment','soil') and not set(p).intersection({'pH','moisture_pct','N_mg_kg','P_mg_kg','K_mg_kg'} if kind=='soil' else {'temperature_C','humidity_pct','rain_mm','wind_kmh'}):raise HTTPException(422,'Enter a measurement with its declared unit')
    if 'boundary' in p:
        try:
            b=json.loads(p['boundary']) if isinstance(p['boundary'],str) else p['boundary']
            if not isinstance(b,list) or not 3<=len(b)<=2000 or not all(isinstance(t,list) and len(t)==2 and -180<=float(t[0])<=180 and -90<=float(t[1])<=90 for t in b):raise ValueError()
            p['boundary']=b
        except (AssertionError,ValueError,TypeError,IndexError):raise HTTPException(422,'Boundary needs at least three [longitude, latitude] points')
    if kind in ('environment','soil'):p['origin']='Manual entry'
    if kind=='scenarios' and any(k in p and not p[k].is_integer() for k in ('days','intervention_day')):raise HTTPException(422,'Day counts must be integers')
    return p

ENV_FIELD_SPECS=(
    ('temperature_c',('temperature_C',),-100.0,80.0,'C'),
    ('humidity_pct',(),0.0,100.0,'%'),
    ('rainfall_mm_24h',('rain_mm',),0.0,5000.0,'mm'),
    ('soil_moisture_vwc_pct',('moisture_pct',),0.0,100.0,'%'),
    ('ph',('pH',),0.0,14.0,'pH'),
    ('n_mg_kg',('N_mg_kg',),0.0,1e9,'mg/kg'),
    ('p_mg_kg',('P_mg_kg',),0.0,1e9,'mg/kg'),
    ('k_mg_kg',('K_mg_kg',),0.0,1e9,'mg/kg'),
)

def _coerce_env_number(key,val,lo,hi):
    if isinstance(val,bool):raise HTTPException(422,f'{key} must be numeric')
    try:
        v=float(val)
        if not math.isfinite(v) or not lo<=v<=hi:raise ValueError()
    except (ValueError,TypeError):raise HTTPException(422,f'{key} must be between {lo} and {hi}')
    return v

def build_env_vector(env_dict=None,*,fetch_weather=False,historical_weather=False):
    """Validate environmental & soil observations without fabricating missing values."""
    if env_dict is None:raw={}
    elif isinstance(env_dict,dict):raw=env_dict
    else:raise HTTPException(422,'Environment payload must be a mapping')
    values={}
    observed_mask={}
    units={}
    field_sources={}
    for canonical,aliases,lo,hi,unit in ENV_FIELD_SPECS:
        units[canonical]=unit
        candidates=[]
        for key in (canonical,*aliases):
            if key in raw and raw[key] is not None:
                candidates.append((key,_coerce_env_number(key,raw[key],lo,hi)))
        if len({round(v,12) for _,v in candidates})>1:
            raise HTTPException(422,f'Conflicting values supplied for {canonical}')
        if candidates:
            values[canonical]=candidates[0][1]
            observed_mask[canonical]=True
            field_sources[canonical]='manual'
        else:
            values[canonical]=None
            observed_mask[canonical]=False
            field_sources[canonical]='missing'
    weather_status='not_requested'
    weather_message=None
    weather_payload=raw.get('weather') if isinstance(raw.get('weather'),dict) else None
    if fetch_weather and weather_payload is None:
        if 'latitude' not in raw or 'longitude' not in raw or raw['latitude'] is None or raw['longitude'] is None:
            raise HTTPException(422,'latitude and longitude are required when fetch_weather is enabled')
        lat=_coerce_env_number('latitude',raw['latitude'],-90.0,90.0)
        lon=_coerce_env_number('longitude',raw['longitude'],-180.0,180.0)
        try:weather_payload=weather(lat,lon,historical=historical_weather)
        except Exception:weather_payload=dict(origin='Unavailable',delivery='offline',message='Enter field observations manually.')
    if weather_payload is not None:
        hourly=weather_payload.get('hourly') if isinstance(weather_payload.get('hourly'),dict) else None
        if weather_payload.get('origin')=='Unavailable' or weather_payload.get('delivery')=='offline' or not hourly:
            weather_status='unavailable'
            weather_message=weather_payload.get('message','Enter field observations manually.')
        else:
            weather_status=str(weather_payload.get('delivery','live'))
            weather_extract={}
            temps=[x for x in hourly.get('temperature_2m',[]) if x is not None and not isinstance(x,bool)]
            hums=[x for x in hourly.get('relative_humidity_2m',[]) if x is not None and not isinstance(x,bool)]
            rains=[x for x in hourly.get('precipitation',[])[:24] if x is not None and not isinstance(x,bool)]
            if temps:weather_extract['temperature_c']=temps[0]
            if hums:weather_extract['humidity_pct']=hums[0]
            if rains:weather_extract['rainfall_mm_24h']=sum(float(x) for x in rains)
            for canonical,_,lo,hi,_ in ENV_FIELD_SPECS:
                if not observed_mask[canonical] and canonical in weather_extract:
                    values[canonical]=_coerce_env_number(canonical,weather_extract[canonical],lo,hi)
                    observed_mask[canonical]=True
                    field_sources[canonical]='weather_api'
    missing_fields=[k for k,obs in observed_mask.items() if not obs]
    sources_used={v for v in field_sources.values() if v!='missing'}
    if sources_used=={'manual'}:origin='Manual entry'
    elif sources_used=={'weather_api'}:origin='Weather service'
    elif sources_used=={'manual','weather_api'}:origin='Mixed'
    elif weather_status=='unavailable':origin='Unavailable'
    else:origin='None provided'
    region=str(raw['region']).strip() if isinstance(raw.get('region'),str) and raw['region'].strip() else 'unknown'
    season=str(raw['season']).strip() if isinstance(raw.get('season'),str) and raw['season'].strip() else 'unknown'
    return {
        'values':values,
        'observed_mask':observed_mask,
        'missing_fields':missing_fields,
        'units':units,
        'provenance':{
            'origin':origin,
            'field_sources':field_sources,
            'weather_status':weather_status,
            'weather_message':weather_message,
            'fabricated':False,
        },
        'region':region,
        'season':season,
    }
def simulate(p):
    validate('scenarios',p)
    base=treated=float(p.get('initial_pct',5))/100
    rows=[]
    for day in range(int(p.get('days',30))+1):
        rows.append(dict(day=day,baseline_pct=round(100*base,4),intervention_pct=round(100*treated,4)))
        r=float(p.get('rate',0.08))*float(p.get('environment_factor',1))
        base=min(1,base+r*base*(1-base))
        factor=1-float(p.get('reduction_pct',0))/100 if day>=p.get('intervention_day',10) else 1
        treated=min(1,treated+r*factor*treated*(1-treated))
    return {'validation':'Illustrative mathematical scenario only','series':rows}

def image_payload(raw,crop=None):
    if len(raw)>10*1024**2:raise HTTPException(413,'Maximum image size is 10 MiB')
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('PNG','JPEG','WEBP') or im.width*im.height>16000000 or min(im.size)<32:raise ValueError()
            fmt=im.format;original=im.size
            im=ImageOps.exif_transpose(im).convert('RGB')
            if crop:
                x,y,w,h=[int(k) for k in crop.split(',')]
                if min(x,y)<0 or min(w,h)<32 or x+w>im.width or y+h>im.height:raise ValueError()
                im=im.crop((x,y,x+w,y+h))
            im.thumbnail((1600,1600));gray=im.convert('L')
            quality=dict(brightness_0_255=round(ImageStat.Stat(gray).mean[0],1),edge_stddev=round(ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).stddev[0],2))
            out=io.BytesIO();im.save(out,'JPEG',quality=86)
            return out.getvalue(),dict(original_format=fmt,original_size=original,size=im.size,quality=quality,sha256=hashlib.sha256(out.getvalue()).hexdigest())
    except (OSError,ValueError,Image.DecompressionBombError):raise HTTPException(422,'Unsupported, oversized or invalid image/crop')

def weather(lat,lon,historical=False):
    key=hashlib.sha256(f'{lat:.4f}/{lon:.4f}/{historical}'.encode()).hexdigest()
    cache=DATA/('weather-'+key+'.json')
    from datetime import date,timedelta
    params={'latitude':lat,'longitude':lon,'hourly':'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m','timezone':'UTC'}
    if historical:
        end=date.today()-timedelta(days=7);params.update(start_date=str(end-timedelta(days=2)),end_date=str(end))
    else:params['forecast_days']=3
    try:
        import time
        if cache.exists() and time.time()-cache.stat().st_mtime<1800:return {**json.loads(cache.read_bytes()),'delivery':'cached'}
        host='archive-api.open-meteo.com/v1/archive' if historical else 'api.open-meteo.com/v1/forecast'
        r=httpx.get('https://'+host,params=params,timeout=5);r.raise_for_status();data=r.json()
        val=dict(origin='Historical reanalysis' if historical else 'Forecast',delivery='live',source='Open-Meteo',retrieved=now(),hourly=data['hourly'],units=data['hourly_units'])
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w',dir=DATA,delete=False) as f:json.dump(val,f)
        os.replace(f.name,cache)
        return val
    except (httpx.HTTPError,KeyError,ValueError):
        if cache.exists():return {**json.loads(cache.read_bytes()),'delivery':'offline cache'}
        return dict(origin='Unavailable',delivery='offline',message='Enter field observations manually.')

def export_rows(rows,fmt,title):
    from fastapi.responses import Response
    data=[dict(r) for r in rows]
    if fmt=='json':content=json.dumps({'report':title,'generated':now(),'records':data},ensure_ascii=False,indent=2);mime='application/json'
    elif fmt=='csv':
        out=io.StringIO();flat=[{**{k:v for k,v in r.items() if k!='payload'},**r.get('payload',{})} for r in data]
        cols=sorted({k for r in flat for k in r}) or ['title','created'];writer=csv.DictWriter(out,fieldnames=cols);writer.writeheader()
        for row in flat:writer.writerow({k:("'"+str(v) if str(v).startswith(('=','+','-','@','\t','\r')) else v) for k,v in row.items()})
        content=out.getvalue();mime='text/csv'
    elif fmt=='pdf':
        out=io.BytesIO();s=getSampleStyleSheet();parts=[Paragraph(escape(title),s['Title']),Paragraph(now()+' UTC | PhytoSim Fieldwork',s['Normal']),Spacer(1,12)]
        from reportlab.graphics.shapes import Drawing,Line,String
        from reportlab.lib.colors import HexColor
        for r in data:
            parts.append(Paragraph(escape(str(r.get('title',title))),s['Heading3']))
            payload=r.get('payload',{})
            series=payload.get('series',[]) if isinstance(payload,dict) else []
            if series:
                chart=Drawing(420,112)
                chart.add(String(10,97,'Illustrative baseline and intervention (%)',fontSize=9))
                for k,col in [('baseline_pct','#346748'),('intervention_pct','#a16c22')]:
                    for j in range(1,len(series)):
                        chart.add(Line(8+(j-1)*400/max(1,len(series)-1),6+.8*series[j-1][k],8+j*400/max(1,len(series)-1),6+.8*series[j][k],strokeColor=HexColor(col)))
                parts.append(chart)
            for k,v in r.items():
                if isinstance(v,dict):
                    for field,value in v.items():
                        if field=='series':continue
                        parts.append(Paragraph(escape(field+' = '+str(value)),s['BodyText']))
                elif k!='owner':parts.append(Paragraph(escape(k+' = '+str(v)),s['BodyText']))
        if not data:parts.append(Paragraph('No records available.',s['BodyText']))
        SimpleDocTemplate(out).build(parts);content=out.getvalue();mime='application/pdf'
    else:raise HTTPException(422,'Use PDF, CSV or JSON')
    return Response(content,media_type=mime,headers={'Content-Disposition':f'attachment; filename="fieldwork-{title}.{fmt}"'})
