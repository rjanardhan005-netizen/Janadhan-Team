from pathlib import Path
import json, sys, hashlib
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'src'))
from phytosim_v4.cvddm_infer import PaperCVDDMPredictor
import torch
from PIL import Image
torch.set_num_threads(3)
ck = root/'models/cvddm/best.pt'
p = PaperCVDDMPredictor(ck, 'cpu')
rows = []
for sample in json.loads((root/'research/samples/samples_manifest.json').read_text()):
    with Image.open(root/sample['relative_path']) as image:
        out = p.diagnose(image)
    rows.append(dict(sample=sample, prediction={k:v for k,v in out.items() if k not in ('latent','disease_logits','checkpoint')}))
assert len(rows)==26
dest = root/'reports/severity_improvement'/sys.argv[1]
dest.write_text(json.dumps(dict(sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),rows=rows),indent=2))
