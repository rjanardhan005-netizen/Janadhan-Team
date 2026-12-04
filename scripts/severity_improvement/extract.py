"""Extract immutable features using original image preprocessing, precision and split order."""
from pathlib import Path
import csv, hashlib, json, sys, time
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from phytosim_v4.cvddm_infer import PaperCVDDMPredictor
OUT = ROOT / "reports/severity_improvement"
OUT.mkdir(parents=True, exist_ok=True)
CHECKPOINT = ROOT / "models/cvddm/best.pt"
GRADES = {"mild":1, "moderate":2, "severe":3, "critical":4}


def stage(row):
    if row["disease"] == "healthy":
        return 0
    if row["severity_kind"] == "source_grade":
        return GRADES[row["severity"]]
    return -1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    data = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT.parent
    sha = digest(CHECKPOINT)
    assert sha == json.loads(CHECKPOINT.with_name("manifest.json").read_text())["checksum_sha256"]
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    predictor = PaperCVDDMPredictor(CHECKPOINT, "cuda")
    model = predictor.model.eval().requires_grad_(False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(sha, dtype, torch.cuda.get_device_name(), flush=True)
    torch.save(model.severity_head.cpu().state_dict(), OUT/"training_original_head.pt")
    model.cuda()
    def decode(row):
        path = data / row["image"]
        with Image.open(path) as image:
            return predictor.transform(image.convert("RGB"))
    with ThreadPoolExecutor(4) as pool, torch.inference_mode():
        for split in ["train", "val", "test"]:
            start = time.monotonic()
            manifest = data / f"data/manifests/images_{split}.csv"
            with manifest.open(encoding="utf-8-sig") as f:
                rows = [r for r in csv.DictReader(f) if split=="test" or stage(r)>0 or
                        (stage(r)==0 and (split=="val" or r["crop"] in {"rice","cotton"}))]
            assert all(r["split"]==split for r in rows)
            outputs = {k:[] for k in ["latent","severity_probs","severity_cum_logits","disease_logits"]}
            for i in range(0,len(rows),64):
                images = torch.stack(list(pool.map(decode, rows[i:i+64]))).cuda()
                with torch.autocast("cuda", dtype=dtype):
                    out = model(images)
                for k in outputs:
                    outputs[k].append(out[k].cpu())
                if i%640==0:
                    print(split,i,len(rows),round(time.monotonic()-start,1),flush=True)
            cache = {k:torch.cat(v) for k,v in outputs.items()}
            cache.update(ids=[r["id"] for r in rows], groups=[r["dup_group_id"] for r in rows],
                         classes=predictor.classes, target=torch.tensor([stage(r) for r in rows]),
                         label=torch.tensor([predictor.classes.index((r["crop"],r["disease"])) for r in rows]),
                         checkpoint=sha, manifest=digest(manifest), precision=str(dtype))
            torch.save(cache,OUT/f"training_{split}.pt")
            if split=="test":
                with (OUT/"training_test.csv").open("w",newline="") as f:
                    w=csv.writer(f)
                    w.writerow("id stage pred_stage p0 p1 p2 p3 p4 raw0 raw1 raw2 raw3 true_class pred_class".split())
                    for j,p in enumerate(cache["severity_probs"]):
                        w.writerow([cache["ids"][j],int(cache["target"][j]),int(p.argmax()),*p.tolist(),
                                    *cache["severity_cum_logits"][j].tolist(),int(cache["label"][j]),
                                    int(cache["disease_logits"][j].argmax())])
    assert sha == digest(CHECKPOINT)


if __name__ == "__main__":
    main()
