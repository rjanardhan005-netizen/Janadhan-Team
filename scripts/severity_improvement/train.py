"""Train only on cached frozen representations. Run fit before evaluate."""
import argparse
import csv
import json
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from extract import ROOT, OUT, digest, CHECKPOINT
from phytosim_v2.losses import CoralOrdinalLoss as Coral, compute_classification_metrics, compute_ordinal_metrics

torch.set_num_threads(2)
torch.manual_seed(417)
WINNER = OUT / "training_selected.pt"


def load(split):
    x = torch.load(OUT/f"training_{split}.pt", map_location="cpu", weights_only=True)
    assert x["checkpoint"] == digest(CHECKPOINT)
    return x


def metrics(p,y):
    pred = p.argmax(1)
    mat = torch.bincount(5*y+pred,minlength=25).reshape(5,5)
    tp = mat.diag()
    support = mat.sum(1)
    f1 = 2*tp/(support+mat.sum(0)).clamp_min(1)
    return {**compute_ordinal_metrics(p,y), "hard_mae":float((y-pred).abs().float().mean()),
            "macro_f1":float(f1[support>0].mean()), "confusion":mat.tolist(),
            "recall":[int(t)/int(n) if n else None for t,n in zip(tp,support)]}


def summary(x,p):
    y = x["target"]
    subsets = {"all":y>=0, "graded":y>0}
    for crop in ("rice","cotton"):
        subsets[crop] = (y>0) & torch.tensor([x["classes"][int(i)][0]==crop for i in x["label"]])
    return {k:metrics(p[m],y[m]) for k,m in subsets.items()}


def routed(x,head,scope,confidence):
    mask = torch.isin(x["disease_logits"].argmax(1), torch.tensor(scope))
    mask &= x["disease_logits"].float().softmax(1).amax(1)>=confidence
    p = x["severity_probs"].float().clone()
    p[mask] = Coral.cumulative_to_stage_probs(head(x["latent"][mask].float()))
    return p


def build(state):
    head = nn.Linear(512,4)
    head.load_state_dict(state)
    return head


def fit(data):
    train,val = load("train"),load("val")
    assert set(train["groups"]).isdisjoint(val["groups"])
    path = data/"data/manifests/images_train.csv"
    assert digest(path)==train["manifest"]
    with path.open(encoding="utf-8-sig") as f:
        ambiguous = {r["id"] for r in csv.DictReader(f)
                     if r["source_dataset"]=="Mendeley_Rice_Sheath_Severity" and r["raw_disease"]=="Stage-1"}
    use = torch.tensor([i not in ambiguous for i in train["ids"]])
    z,y = train["latent"][use].float(),train["target"][use]
    assert y.min()==0
    scope = sorted(set(train["label"][train["target"]>0].tolist()))
    original = torch.load(OUT/"training_original_head.pt",weights_only=True)
    baseline = summary(val,val["severity_probs"])
    def rank(m):
        return (m["graded"]["macro_f1"],m["graded"]["osl_exact"],-m["graded"]["hard_mae"])
    results = {"original":baseline}
    winner = "original"
    state = original
    count = y.bincount().float()
    for mode in ("uniform","sqrt_weight","balanced_sampler"):
        head = build(original)
        optimizer = torch.optim.AdamW(head.parameters(),lr=0.0005,weight_decay=0.01)
        for epoch in range(1,41):
            indices = (torch.multinomial(1/count[y],len(y),replacement=True)
                       if mode=="balanced_sampler" else torch.randperm(len(y)))
            for ix in indices.split(128):
                r = head(z[ix])
                target = (y[ix,None]>=torch.arange(1,5)).float()
                bce = F.binary_cross_entropy_with_logits(Coral.monotone_thresholds(r),target,reduction="none").mean(1)
                expected = Coral.cumulative_to_stage_probs(r) @ torch.arange(5).float()
                loss = bce+0.25*F.smooth_l1_loss(expected,y[ix].float(),beta=0.5,reduction="none")
                weights = count[y[ix]].rsqrt() if mode=="sqrt_weight" else torch.ones_like(loss)
                optimizer.zero_grad()
                ((loss*weights).sum()/weights.sum()).backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                optimizer.step()
            if epoch not in (1,3,5,10,20,40):
                continue
            for confidence in (0.,0.8,0.95):
                name = f"{mode}_{epoch}_conf{confidence}"
                with torch.no_grad():
                    m = results[name] = summary(val,routed(val,head,scope,confidence))
                if m["all"]["recall"][0]>=baseline["all"]["recall"][0] and rank(m)>rank(results[winner]):
                    winner,state = name,deepcopy(head.state_dict())
    packet = {"selected":winner, "confidence":float(winner.split("_conf")[-1]) if winner!="original" else 0., "scope_indices":scope,"scope":[train["classes"][i] for i in scope],
              "checkpoint":train["checkpoint"],"counts":count.tolist(),"excluded_ambiguous":int((~use).sum()),
              "criterion":"maximize graded macro-F1, then exact, then lower hard MAE, healthy recall >= baseline",
              "experimental":True}
    torch.save({**packet,"state_dict":state},WINNER)
    (OUT/"training_validation.json").write_text(json.dumps({**packet,"sha256":digest(WINNER),"results":results},indent=2))
    print(packet,baseline["graded"],results[winner]["graded"])


@torch.no_grad()
def evaluate():
    lock = json.loads((OUT/"training_validation.json").read_text())
    assert digest(WINNER)==lock["sha256"]
    packet = torch.load(WINNER,weights_only=True)
    x = load("test")
    for split in ("train","val"):
        assert set(x["groups"]).isdisjoint(load(split)["groups"])
    assert packet["checkpoint"]==x["checkpoint"]
    p = x["severity_probs"]
    logits = x["disease_logits"]
    baseline = compute_classification_metrics(logits,x["label"])
    before = logits.clone()
    candidate = routed(x,build(packet["state_dict"]),packet["scope_indices"],packet["confidence"]) if packet["selected"]!="original" else p
    assert torch.equal(logits,before)
    report = {"selected":packet["selected"],"head_sha256":digest(WINNER),
              "original":summary(x,p),"selected_result":summary(x,candidate),
              "disease_before":baseline,"disease_after":compute_classification_metrics(logits,x["label"]),
              "disease_check":"sidecar has read-only access to the same frozen logits; exact tensor equality asserted"}
    (OUT/"training_test.json").write_text(json.dumps(report,indent=2))
    print(baseline,report["original"]["all"],report["original"]["graded"],report["selected_result"]["graded"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["fit","evaluate"])
    parser.add_argument("--data-root",type=type(ROOT),default=ROOT.parent)
    args = parser.parse_args()
    fit(args.data_root) if args.action=="fit" else evaluate()

