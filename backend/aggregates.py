"""Reproducible report rows. All observations are scoped to the requesting account."""
import json
from sqlalchemy import select
from backend.db import ROOT,now,records,engine
def rows(db,owner,kind):
    def owned(k):
        t=records[k]
        return [dict(r) for r in db.execute(select(t).where(t.c.owner==owner).order_by(t.c.created)).mappings()]
    if kind=='diagnostics':return [{'time':now(),'database':engine.dialect.name,'inference':'unavailable','service':'PhytoSim Fieldwork'}]
    if kind=='research':
        results=[]
        for name in ('benchmark','progression'):
            data=json.loads((ROOT/'resources'/(name+'.json')).read_bytes())
            for track,values in data['results'].items():
                for metric,value in (values if isinstance(values,dict) else {track:values}).items():
                    results.append(dict(title=track,metric=metric,value=value,source=data['source'],sha256=data['sha256'],validation=data['status']))
        return results+owned('metrics')
    data=owned(kind)
    if kind=='farms':
        fields=owned('fields');scans=owned('scans');soil=owned('soil')
        for farm in data:
            ids={f['id'] for f in fields if f['parent_id']==farm['id']}
            farm['payload']={**farm['payload'],'field_count':len(ids),'scan_count':sum(s['parent_id'] in ids for s in scans),'soil_samples':sum(s['parent_id'] in ids for s in soil),'disease_status':'Unavailable','source':'Owned field records','validation':'User observations'}
    return data
