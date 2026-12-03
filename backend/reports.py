"""Small local report queue. Jobs and completed files survive process restarts."""
from threading import Event,Thread
from fastapi import HTTPException
from sqlalchemy import select,update
from backend.db import *
from backend.services import export_rows
stop=Event()
def run():
    t=records['reports'];folder=DATA/'reports';folder.mkdir(exist_ok=True)
    while not stop.is_set():
        with Session(engine) as db,db.begin():
            rows=db.execute(select(t).where(t.c.payload['state'].as_string()=='queued').limit(1)).mappings().all()
            for row in rows:
                p=dict(row['payload'])
                try:
                    kind,fmt=p['collection'],p['format']
                    from backend.aggregates import rows as report_rows
                    data=report_rows(db,row['owner'],kind)
                    out=export_rows(data,fmt,kind);(folder/(row['id']+'.'+fmt)).write_bytes(out.body);p.update(state='ready',generated=now(),count=len(data))
                except Exception as e:p.update(state='failed',error=type(e).__name__)
                db.execute(update(t).where(t.c.id==row['id']).values(payload=p))
        stop.wait(.8)
import json
def start():
    stop.clear();worker=Thread(target=run,daemon=True);worker.start();return worker
