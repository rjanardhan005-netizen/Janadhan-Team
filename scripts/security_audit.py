"""Run in its own interpreter. Only the final evidence JSON persists."""
import asyncio
import hashlib
import io
import json
import os
import secrets
import statistics
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from pathlib import Path

import httpx
from PIL import Image
from sqlalchemy import event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
results = {}


def check(group, label, condition, evidence=None):
    results.setdefault(group, []).append(dict(check=label, passed=bool(condition), observed=evidence))


async def audit(tmp):
    os.environ.update(PHYTO_DATA_DIR=tmp, DATABASE_URL="", PHYTO_HTTPS="0")
    from backend import main as m
    assert Path(m.engine.url.database).resolve().parent == Path(tmp).resolve()
    assert all(type(adapter) is m.gateway.Disabled for adapter in m.gateway.registry.values())
    async with m.app.router.lifespan_context(m.app), AsyncExitStack() as stack:
        async def client(i):
            return await stack.enter_async_context(httpx.AsyncClient(
                base_url="http://localhost", transport=httpx.ASGITransport(app=m.app, client=(f"127.0.0.{i}", 1234))))
        anon,a,b,admin,other = [await client(i) for i in range(1,6)]
        pw=secrets.token_urlsafe(24)
        def credentials(name):return {"email":name+"@audit.invalid","password":pw}
        async def register(c,name):
            r=await c.post("/api/auth/register",json=credentials(name))
            r.raise_for_status()
            return r.json()["recovery_key"]
        recovery=await register(a,"alice")
        await register(b,"bob")
        await register(admin,"operator")
        with m.engine.begin() as db:
            db.execute(m.users.update().where(m.users.c.email=="operator@audit.invalid").values(role="admin"))
        async def record(c,k,title,parent=None):
            r=await c.post("/api/records/"+k,json={"title":title,"parent_id":parent})
            r.raise_for_status()
            return r.json()["id"]
        async def codes(group,label,requests,expected):
            actual=[(await req).status_code for req in requests]
            check(group,label,actual==expected,dict(actual=actual,expected=expected))
        fa=await record(a,"farms","Orchard A")
        fb=await record(b,"farms","Orchard B")
        field=await record(a,"fields","Plot A",fa)
        for c,k,ids in [(a,"farms",[fa]),(b,"farms",[fb]),(a,"fields",[field]),(b,"fields",[])]:
            r=await c.get("/api/records/"+k)
            check("01","Owned "+k+" listing",r.status_code==200 and [x["id"] for x in r.json()]==ids)
        await codes("01","Foreign farm as parent",[b.post("/api/records/fields",json={"title":"Other","parent_id":fa})],[404])
        img=io.BytesIO()
        Image.new("RGB",(48,48)).save(img,"PNG")
        async def upload(c,data,name="leaf.png",suffix=""):
            return await c.post("/api/scan/"+field+suffix,files={"file":(name,data,"image/png")})
        scan=(await upload(a,img.getvalue())).json()["id"]
        await codes("02","Image read by owner, other researcher and guest; foreign upload",[
            a.get("/api/image/"+scan),b.get("/api/image/"+scan),anon.get("/api/image/"+scan),upload(b,img.getvalue())],[200,404,401,404])
        conv=await record(a,"conversations","Private notebook")
        own_conv=await record(b,"conversations","Other notebook")
        msg=(await a.post("/api/chat/"+conv,json={"text":"apple"})).json()["id"]
        await codes("03","Owner export; foreign export, send, edit and attachment",[
            a.get("/api/chat/"+conv+"/export"),b.get("/api/chat/"+conv+"/export"),b.post("/api/chat/"+conv,json={"text":"apple"}),
            b.put("/api/chat/"+conv+"/"+msg,json={"text":"rice"}),b.post("/api/chat/"+own_conv,json={"text":"apple","attachment":scan})],[200,404,404,404,404])
        for k,i in [("farms",fa),("fields",field),("conversations",conv)]:
            path="/api/records/"+k+"/"+i
            await codes("04","Foreign "+k+" update/delete",[b.put(path,json={"title":"Replacement"}),b.delete(path)],[404,404])
            check("04","Original "+k+" preserved",any(r["id"]==i and r["title"]!="Replacement" for r in (await a.get("/api/records/"+k)).json()))
        await codes("05","Guest, researcher, administrator",[c.get("/api/admin") for c in (anon,b,admin)],[401,403,200])
        data=(await admin.get("/api/admin")).json()
        check("05","Account directory excludes credential fields",len(data["users"])==3 and all(set(u)=={"name","email","role","created"} for u in data["users"]))
        settings={"component":"AKM","provider":"disabled","model_id":"private-A"}
        await codes("06","Guest/owner save",[c.post("/api/configuration",json=settings) for c in (anon,a)],[401,200])
        await b.post("/api/configuration",json={**settings,"model_id":"private-B"})
        for c,tag in [(a,"private-A"),(b,"private-B")]:
            configs=(await c.get("/api/records/model_configurations")).json()
            check("06","Per-account config isolation",len(configs)==1 and configs[0]["payload"]["model_id"]==tag)
        await codes("06","Generic config mutation forbidden; anonymous probe forbidden",[
            b.delete("/api/records/model_configurations/"+configs[0]["id"]),anon.post("/api/configuration/AKM/test")],[403,401])
        async def fresh_session():
            r=await other.post("/api/auth/login",json=credentials("alice"));r.raise_for_status()
            return other.cookies["phyto"]
        tok=await fresh_session()
        with m.engine.begin() as db:
            db.execute(m.sessions.update().where(m.sessions.c.token==m.digest(tok)).values(expires=int(time.time())-1))
        await codes("07","Expired server-side session",[other.get("/api/me")],[401])
        tok=await fresh_session()
        await other.post("/api/logout")
        async def replay(token):return await anon.get("/api/me",headers={"Cookie":"phyto="+token})
        await codes("08","Replay saved cookie after logout",[replay(tok)],[401])
        old=[a.cookies["phyto"],await fresh_session()]
        newpw=secrets.token_urlsafe(24)
        payload={**credentials("alice"),"recovery":recovery,"password":newpw}
        r=await anon.post("/api/auth/recover",json=payload);r.raise_for_status();rotated=r.json()["recovery_key"]
        await codes("09","Both previously valid sessions revoked",[replay(t) for t in old],[401,401])
        await codes("09","Old password rejected, new password accepted",[a.post("/api/auth/login",json=credentials("alice")),a.post("/api/auth/login",json={**credentials("alice"),"password":newpw})],[401,200])
        check("10","Recovery key changed",rotated!=recovery)
        await codes("10","Old key refused, replacement key usable once, replay refused",[anon.post("/api/auth/recover",json={**payload,"recovery":key}) for key in (recovery,rotated,rotated)],[401,200,401])
        # Set the local in-memory bucket immediately before each limit. Two actual HTTP requests cross it.
        import importlib
        limiter=await client(20)
        for auth,limit,path in [(True,40,"/api/auth/login"),(False,400,"/api/health")]:
            bucket=m.hits[("127.0.0.20",auth)];bucket.extend([time.monotonic()]*(limit-1))
            async def limited():return await limiter.post(path,json=credentials("missing")) if auth else await limiter.get(path)
            good=401 if auth else 200
            await codes("11",f"Bucket boundary {limit}",[limited(),limited()],[good,429])
            bucket.clear();bucket.extend([time.monotonic()-61]*limit)
            await codes("11","Expired window admits request",[limited()],[good])
        duplicate=await anon.post("/api/auth/register",json=credentials("bob"))
        new=await anon.post("/api/auth/register",json=credentials("newuser"))
        check("12","Registration conceals account existence",duplicate.status_code==new.status_code and set(duplicate.json())==set(new.json()),[duplicate.status_code,new.status_code])
        await anon.post("/api/logout")
        for action in ("login","recover"):
            responses=[await anon.post("/api/auth/"+action,json={**credentials(name),"password":"unrelated-password","recovery":"unused-fixture"}) for name in ("bob","absent")]
            check("12",action+" failure response parity",responses[0].status_code==responses[1].status_code==401 and responses[0].json()==responses[1].json())
        times={"bob":[],"absent":[]}
        for i in range(9):
            for name in (("bob","absent") if i%2==0 else ("absent","bob")):
                start=time.perf_counter_ns()
                r=await other.post("/api/auth/login",json={**credentials(name),"password":"unrelated-password"})
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert r.status_code==401
                if i:times[name].append(round(elapsed,3))
        m1,m2=map(statistics.median,times.values())
        check("13","Failed login median gap below 5 ms (local screening threshold)",abs(m1-m2)<5,{"known_ms":times["bob"],"unknown_ms":times["absent"],"median_gap_ms":round(m1-m2,3)})
        # All requests below use disposable records and in-process transport.
        body={"title":"Origin test"}
        async def origin(value):
            return await b.post("/api/records/farms",json=body,headers={"Origin":value})
        await codes("14","Matching and unrelated origins",[origin("http://localhost"),origin("https://example.invalid")],[200,403])
        await codes("14","Different scheme is a different origin",[origin("https://localhost")],[403])
        cookie=(await other.post("/api/auth/login",json=credentials("bob"))).headers["set-cookie"].lower()
        check("14","Session cookie HttpOnly and SameSite Strict","httponly" in cookie and "samesite=strict" in cookie)
        needle="O'Brien Orchard"
        await record(b,"farms",needle)
        statements=[]
        def observe(conn,cursor,statement,parameters,context,many):
            if needle in str(parameters):statements.append(statement)
        event.listen(m.engine,"before_cursor_execute",observe)
        try:
            r=await b.get("/api/records/farms",params={"q":needle})
            knowledge=await b.get("/api/knowledge",params={"q":"apple","crop":needle})
        finally:event.remove(m.engine,"before_cursor_execute",observe)
        check("15","Quoted title and literal crop filter use separate bound values",r.status_code==knowledge.status_code==200 and [x["title"] for x in r.json()]==[needle] and knowledge.json()==[] and len(statements)>=2 and all(needle not in s for s in statements),{"captured_statements":len(statements)})
        await a.post("/api/auth/login",json={**credentials("alice"),"password":newpw})
        small=io.BytesIO();Image.new("RGB",(8,8)).save(small,"PNG")
        await codes("16","Valid decode, invalid bytes, low resolution, invalid crop, over-size",[upload(a,img.getvalue()),upload(a,b"invalid"),upload(a,small.getvalue()),upload(a,img.getvalue(),suffix="?crop=0,0,100,100"),upload(a,b"x"*(10*1024**2+1))],[200,422,422,422,413])
        for path in ("/api/me","/dashboard/"):
            r=await b.get(path)
            check("17","Defensive response headers "+path,r.status_code==200 and r.headers.get("x-content-type-options")=="nosniff" and r.headers.get("referrer-policy")=="same-origin" and (not path.startswith("/api") or r.headers.get("cache-control")=="no-store"))
            if path=="/dashboard/":check("17","HTML has a frame embedding policy","x-frame-options" in r.headers or "frame-ancestors" in r.headers.get("content-security-policy",""),{"CSP":r.headers.get("content-security-policy"),"XFO":r.headers.get("x-frame-options")})
        err=await origin("https://example.invalid")
        check("17","Policy headers on middleware-generated denial",err.headers.get("cache-control")=="no-store" and err.headers.get("x-content-type-options")=="nosniff",dict(err.headers))
        emails=[credentials(n)["email"] for n in ("alice","bob","operator","newuser")]
        markers=emails+[pw,newpw,recovery,rotated,fa,fb,field,conv,scan]
        for path in ("health","catalog","contracts","schemas","research","studies","../openapi.json","../docs","../redoc"):
            r=await anon.get("/api/"+path)
            check("18","Anonymous response excludes fixture identifiers and secrets: "+path,r.status_code==200 and all(value not in r.text for value in markers),r.status_code)
        await codes("18","Private inventory requires login",[anon.get("/api/summary"),anon.get("/api/records/audit_logs")],[401,401])
        j=(await a.post("/api/jobs/farms/json")).json()["id"]
        for _ in range(40):
            r=await a.get("/api/jobs/"+j)
            if r.status_code!=409:break
            await asyncio.sleep(.1)
        check("19","Completed job contains only owner's farm",r.status_code==200 and [x["id"] for x in r.json()["records"]]==[fa])
        export=await b.get("/api/export/farms/json")
        check("19","Interactive export excludes other owner",export.status_code==200 and all(x["id"]!=fa for x in export.json()["records"]) and any(x["id"]==fb for x in export.json()["records"]))
        await codes("19","Foreign and anonymous job download, anonymous export",[b.get("/api/jobs/"+j),anon.get("/api/jobs/"+j),anon.get("/api/export/farms/json")],[404,401,401])
        for component,inputs in [("CVDDM",{"image_id":scan}),("MCCE",{"image_id":scan,"measurements":{},"observed_mask":{}}),("AKM",{"messages":[]}),("DPSM",{"initial_state":{"severity":0.25},"events":[],"duration":1})]:
            request={"component":component,"inputs":inputs}
            r=await a.post("/api/gateway",json=request)
            check("20","Owned request uses disabled adapter: "+component,r.status_code==200 and r.json()["available"] is False and r.json()["outputs"] is None)
            await codes("20","Unauthenticated "+component,[anon.post("/api/gateway",json=request)],[401])
            if "image_id" in inputs:await codes("20","Foreign image "+component,[b.post("/api/gateway",json=request)],[404])
        # Control 21: Account-specific login throttling across distinct client IPs
        acct_email="throttle-target@audit.invalid"
        m.acct_hits[acct_email].extend([time.monotonic()]*15)
        throttled_client=await client(99)
        tr=await throttled_client.post("/api/auth/login",json={"email":acct_email,"password":"wrong-password-123"})
        check("21","Per-account brute-force throttling across IPs",tr.status_code==429,tr.status_code)
        m.acct_hits[acct_email].clear()


if __name__=="__main__":
    if not __debug__:raise SystemExit("Run without Python optimization")
    with tempfile.TemporaryDirectory(prefix="fieldwork-auth-audit-") as temp:
        asyncio.run(audit(temp))
    paths=["main","db","services","gateway","reports","extra","aggregates"]
    evidence={"executed_utc":datetime.now(timezone.utc).isoformat(),"storage":"disposable SQLite, removed after execution","transport":"in-process ASGI; no sockets, model weights or external providers","source_sha256":{p:hashlib.sha256((ROOT/"backend"/(p+".py")).read_bytes()).hexdigest() for p in paths},"controls":results}
    evidence["checks"]=sum(len(x) for x in results.values())
    evidence["failed"]=sum(not x["passed"] for xs in results.values() for x in xs)
    (ROOT/"SECURITY_VALIDATION.json").write_text(json.dumps(evidence,indent=2),encoding="utf8")
    print(f"{len(results)} control groups; {evidence['checks']} assertions; {evidence['failed']} failed")
    sys.exit(1 if evidence["failed"] else 0)
