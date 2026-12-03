from io import BytesIO
from fastapi import APIRouter,Depends,HTTPException
from pydantic import BaseModel,Field,ValidationError
from sqlalchemy import select,delete
from backend.db import *
from backend.contracts import schemas
from backend.services import export_rows
import json
class MetricGroup(BaseModel):
    experiment:str=Field(min_length=1,max_length=220)
    source:str=Field(min_length=1,max_length=1000)
    dataset:str=Field(min_length=1,max_length=220)
    metrics:dict[str,float]=Field(max_length=100)
    labels:list[str]=Field(default_factory=list,max_length=200)
    confusion:list[list[int]]=Field(default_factory=list,max_length=200)
def routes(user):
    router=APIRouter()
    @router.get('/api/schemas')
    def wire():return {k:{'input':v[0].model_json_schema(),'output':v[1].model_json_schema()} for k,v in schemas.items()}
    @router.delete('/api/knowledge/{i}')
    def remove(i:str,db=Depends(session),u=Depends(user)):
        if not db.execute(select(docs.c.id).where(docs.c.id==i,docs.c.owner==u['id'])).first():raise HTTPException(404,'Private reference unavailable')
        db.execute(delete(docs).where(docs.c.id==i));return {'ok':True}
    @router.post('/api/research/import')
    def research(a:MetricGroup,db=Depends(session),u=Depends(user)):
        import math
        if not a.metrics or any(not math.isfinite(v) for v in a.metrics.values()):raise HTTPException(422,'Expected finite metrics')
        if a.confusion and (len(a.labels)!=len(a.confusion) or any(len(row)!=len(a.labels) or any(n<0 for n in row) for row in a.confusion)):raise HTTPException(422,'Invalid confusion matrix')
        r=add(db,'experiments',u['id'],a.experiment,{'source':a.source,'dataset':a.dataset,'validation_status':'Imported','labels':a.labels,'confusion':a.confusion})
        for k,v in a.metrics.items():add(db,'metrics',u['id'],k,{'metric':k,'value':v,'source':a.source,'validation_status':'Imported'},r['id'])
        add(db,'audit_logs',u['id'],'Imported research results',{'experiment':r['id']});return r
    @router.get('/api/studies')
    def studies():return json.loads((ROOT/'resources/progression.json').read_bytes())
    return router
