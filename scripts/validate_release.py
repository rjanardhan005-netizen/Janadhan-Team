"""Assemble evidence from actual suite outputs, the live server and saved research files."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,urllib.request,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_bytes())
suite=ET.parse(ROOT/'validation/backend.xml').getroot().find('testsuite')
browser=read('validation/browser.json')['stats']
assert suite.get('errors')==suite.get('failures')=='0' and browser['unexpected']==browser['flaky']==browser['skipped']==0
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open('http://127.0.0.1:8974/api/health',timeout=3) as r:health=json.load(r)
with opener.open('http://127.0.0.1:8974/api/schemas',timeout=3) as r:components=list(json.load(r))
with opener.open('http://127.0.0.1:8974/dashboard/',timeout=3) as r:assert r.status==200
sources={}
local_mirrors={'benchmark':ROOT/'research/benchmarks/cvddm_eval_test.json','progression':ROOT/'research/evaluation/dpsm_v2_held_site_season.json'}
for filename in ('benchmark','progression'):
    item=read('resources/'+filename+'.json')
    target=(ROOT.parent/item['source']) if (ROOT.parent/item['source']).exists() else local_mirrors[filename]
    actual=hashlib.sha256(target.read_bytes()).hexdigest()
    assert actual==item['sha256'];sources[item['source']]=actual
refs=read('resources/references.json')
weather=[json.loads(p.read_bytes()) for p in (ROOT/'var').glob('weather-*.json')]
record={'verified_utc':datetime.now(timezone.utc).isoformat(),'deployment':'Windows loopback / SQLite / served Next.js static export','health':health,'backend_tests':suite.attrib,'browser_tests':browser,'browser_evidence':['validation/browser.json','validation/dashboard.png','validation/mobile.png'],'browser':'Microsoft Edge desktop and 390 x 844 mobile emulation','accessibility':'Authenticated dark dashboard with axe WCAG 2 A, AA and 2.1 AA rules','routes':[p.parent.name for p in sorted((ROOT/'out').glob('*/index.html')) if p.parent.name not in ('404','_not-found')]+['/'],'dependencies_found':{k:importlib.util.find_spec(k) is not None for k in ('torch','tensorflow','ollama')},'contracts':components,'knowledge':{'references':len(refs),'crops':len({r['crop'] for r in refs}),'crop_disease_index_pairs':len({(r['crop'],r['disease']) for r in refs})},'archived_sources_sha256':sources,'weather_checks':[{'source':w['source'],'origin':w['origin'],'retrieved':w['retrieved'],'hourly_samples':len(w['hourly']['time'])} for w in weather],'unverified':['PostgreSQL live deployment','Docker runtime deployment','physical mobile camera','authenticated external inference']}
(ROOT/'APPLICATION_VALIDATION.json').write_text(json.dumps(record,indent=2))
print('Release evidence recorded',record['verified_utc'])
