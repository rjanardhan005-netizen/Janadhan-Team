"""Secondary deployment-precision sensitivity check. No fitting or threshold updates."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import torch
from PIL import Image
from extract import ROOT, OUT, CHECKPOINT, PaperCVDDMPredictor, digest
from train import load, summary, compute_classification_metrics
from phytosim_v4.severity_sidecar import SeveritySidecar


@torch.inference_mode()
def main(data):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(1)
    x = load("test")
    path = data/"data/manifests/images_test.csv"
    assert digest(path)==x["manifest"]
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows]==x["ids"]
    predictor = PaperCVDDMPredictor(CHECKPOINT,"cuda")
    head = SeveritySidecar(CHECKPOINT,predictor.classes)

    def decode(r):
        with Image.open(data/r["image"]) as im:
            return predictor.transform(im.convert("RGB"))

    original, candidate, labels = [], [], []
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(rows),32):
            images = torch.stack(list(pool.map(decode,rows[i:i+32]))).cuda()
            out = predictor.model(images)
            z, logits, p = [out[k].cpu() for k in ("latent","disease_logits","severity_probs")]
            before = logits.clone()
            updated = p.clone()
            for j in range(len(p)):
                result = head.predict(z[j:j+1],logits[j:j+1])
                if result is not None:
                    updated[j] = result[0]
            assert torch.equal(before,logits)
            labels.append(logits)
            original.append(p)
            candidate.append(updated)
            if i%1024==0:
                print(i,flush=True)
    logits = torch.cat(labels)
    report = {"mode":"CUDA FP32, cuDNN TF32 enabled, matmul TF32 disabled, batch 32",
              "disease":compute_classification_metrics(logits,x["label"]),
              "classification_flips_vs_bf16":int((logits.argmax(1)!=x["disease_logits"].argmax(1)).sum()),
              "disease_logits_unchanged":True,
              "original":summary(x,torch.cat(original)), "selected_result":summary(x,torch.cat(candidate))}
    (OUT/"training_precision.json").write_text(json.dumps(report,indent=2))
    print(report["disease"],report["original"]["graded"],report["selected_result"]["graded"])


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent)
