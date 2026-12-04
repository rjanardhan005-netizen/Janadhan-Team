import os,tempfile,asyncio,io,sys
from pathlib import Path
from unittest.mock import patch
import pytest,httpx
from PIL import Image
from backend import gateway
sandbox=tempfile.TemporaryDirectory()
os.environ['PHYTO_DATA_DIR']=sandbox.name
from backend.main import app
from backend.services import simulate,image_payload,weather
def test_cpu_dependency_boundary():
    import importlib.util
    for name in ('tensorflow','ollama'):assert importlib.util.find_spec(name) is None
    if importlib.util.find_spec('torch') is not None:
        if os.getenv('PHYTOSIM_REQUIRE_CPU_ONLY')=='1':
            pytest.fail('torch must not be installed in CPU-only CI mode')
        pytest.skip('Running in GPU/PyTorch environment (.venv_gpu); CPU-only boundary enforced in .venv')
    assert importlib.util.find_spec('torch') is None
def test_adapter_contract_example():
    class FixtureAdapter:
        def infer(self,request):
            return gateway.Result(component=request.component,available=True,status='complete',outputs={'text':'fixture','citations':[]},error_code=None,provenance='Unit test fixture')
    q=gateway.Request(component='AKM',inputs={'messages':[]})
    assert FixtureAdapter().infer(q).outputs['text']=='fixture'
    from backend.akm_engine import is_llm_enabled
    if not is_llm_enabled():
        assert gateway.registry['AKM'].infer(q).outputs is None
    else:
        assert isinstance(gateway.registry['AKM'].infer(q).outputs, dict)
def test_illustrative_math():
    a={'days':4,'intervention_day':1,'reduction_pct':100}
    assert simulate(a)==simulate(a)
    t=simulate(a)['series'];assert t[0]['baseline_pct']==5 and t[-1]['baseline_pct']>t[-1]['intervention_pct']==t[1]['intervention_pct']
def test_weather_offline():
    with patch('backend.services.httpx.get',side_effect=httpx.ConnectError('offline')):
        assert weather(1,2)['delivery']=='offline'
    response=httpx.Response(200,json={'hourly':{'time':[]},'hourly_units':{}},request=httpx.Request('GET','https://example.org'))
    with patch('backend.services.httpx.get',return_value=response):assert weather(1,2)['delivery']=='live'
    assert weather(1,2)['delivery']=='cached'
def test_workflows():
    async def run():
        async with app.router.lifespan_context(app),httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://localhost') as c:
            get=c.get;post=c.post
            assert (await get('/api/health')).json()['status']=='ready'
            assert (await get('/api/records/farms')).status_code==401
            a=dict(email='test@example.org',password='testing-strong-pass')
            r=await post('/api/auth/register',json=a);assert r.status_code==200,r.text;key=r.json()['recovery_key']
            assert (await get('/api/admin')).status_code==403
            assert (await post('/api/records/farms',headers={'origin':'https://outside.example'},json={'title':'A'})).status_code==403
            async def record(k,t,p={},parent=None):
                r=await post('/api/records/'+k,json={'title':t,'payload':p,'parent_id':parent});assert r.status_code==200,r.text;return r.json()['id']
            farm=await record('farms','Test farm')
            field=await record('fields','Plot',{'boundary':[[0,0],[0,1],[1,1]],'crop':'rice'},farm)
            assert (await post('/api/records/soil',json={'title':'Bad','parent_id':field,'payload':{'pH':15}})).status_code==422
            await record('soil','Probe',{'pH':6.1},field)
            assert (await get('/api/summary')).json()['soil']==1
            assert (await post('/api/import/soil?parent='+field,files={'file':('r.csv','title,pH\nx,6\ny,30')})).status_code==422
            assert (await get('/api/summary')).json()['soil']==1
            img=io.BytesIO();Image.new('RGB',(64,64),'white').save(img,'PNG')
            for duplicate in (False,True):
                r=await post('/api/scan/'+field,files={'file':('leaf.png',img.getvalue(),'image/png')});assert r.status_code==200,r.text;assert r.json()['payload']['duplicate']==duplicate
            scan=r.json()['id'];assert (await get('/api/image/'+scan)).headers['content-type']=='image/jpeg'
            assert (await post('/api/scan/'+field,files={'file':('fake.jpg',b'invalid')})).status_code==422
            assert len((await get('/api/catalog')).json()['crops'])==13
            refs=await get('/api/knowledge?q=apple');assert refs.status_code==200,refs.text;assert refs.json()
            conv=await record('conversations','Notebook')
            r=await post('/api/chat/'+conv,json={'text':'apple','attachment':scan});assert r.status_code==200,r.text
            assert r.json()['payload']['references']
            assert (await c.put('/api/chat/'+conv+'/'+r.json()['id'],json={'text':'rice'})).status_code==200
            assert (await get('/api/chat/'+conv+'/export')).json()['records'][0]['payload']['query']=='rice'
            await record('scenarios','Trial',{'days':4},field)
            assert len((await get('/api/records/simulation_results')).json()[0]['payload']['series'])==5
            for fmt in ('json','pdf','csv'):
                r=await get('/api/export/soil/'+fmt);assert r.status_code==200 and len(r.content)>30
            j=(await post('/api/jobs/soil/pdf')).json()['id']
            for _ in range(20):
                r=await get('/api/jobs/'+j)
                if r.status_code==200:break
                await asyncio.sleep(.15)
            assert r.content.startswith(b'%PDF')
            gw_cv=(await post('/api/gateway',json={'component':'CVDDM','inputs':{'image_id':scan}})).json()
            assert gw_cv['status']==('complete' if gateway.TORCH_AVAILABLE else 'unavailable')
            from backend.akm_engine import is_llm_enabled
            assert (await post('/api/gateway',json={'component':'AKM','inputs':{'messages':[{'role':'user','content':'hi'}]}})).json()['status']==('complete' if is_llm_enabled() else 'unavailable')
            imported={'experiment':'Held-out fixture','source':'Unit test','dataset':'Fixture','metrics':{'accuracy':0.5},'labels':['a','b'],'confusion':[[1,1],[1,1]]}
            assert (await post('/api/research/import',json=imported)).status_code==200
            assert (await post('/api/research/import',json={**imported,'labels':['a']})).status_code==422
            assert len((await get('/api/schemas')).json())==4
            assert (await get('/api/export/farms/json')).json()['records'][0]['payload']['field_count']==1
            assert (await get('/api/studies')).json()['results']['no_intervention']['held_out_site_seasons']==15
            assert (await get('/api/research')).json()['results']['track2_108']['count']==12940
            await post('/api/logout');await post('/api/auth/register',json={**a,'email':'other@example.org'})
            assert (await get('/api/records/farms')).json()==[] and (await get('/api/image/'+scan)).status_code==404
            assert (await post('/api/records/fields',json={'title':'foreign','parent_id':farm})).status_code==404
            await post('/api/logout');a['password']='new-strong-password'
            assert (await post('/api/auth/recover',json={**a,'recovery':key})).status_code==200
            assert (await post('/api/auth/recover',json={**a,'recovery':key})).status_code==401
            assert (await post('/api/auth/login',json=a)).status_code==200
            assert (await get('/api/summary')).json()['fields']==1
    asyncio.run(run())
    from backend.db import engine
    engine.dispose()
