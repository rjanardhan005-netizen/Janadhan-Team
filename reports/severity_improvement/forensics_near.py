from pathlib import Path
import csv, json, itertools, collections, sys
out=Path(__file__).resolve().parent
def run(path):
    data={}
    for split in ("train","val","test"):
        with (path / f"images_{split}.csv").open(encoding="utf-8-sig", newline="") as f:
            data[split]=[(r["id"],int(r["dhash"],16),r["crop"],r["severity"]) for r in csv.DictReader(f) if r["severity"]]
    report={}
    for a,b in itertools.combinations(data,2):
        pairs=[]
        nearest=collections.Counter()
        for i,h,c,s in data[b]:
            best=min(((h^g).bit_count(),j,t) for j,g,d,t in data[a] if c==d)
            nearest[best[0]]+=1
            if best[0]<=5:
                pairs.append([i,best[1],best[0],c,s,best[2]])
        report[f"{b} to {a}"]={"nearest_hamming_distance_counts":dict(sorted(nearest.items())),
                              "nearest_at_most_five_bits":pairs}
    return report
if __name__=="__main__":
    r=run(Path(sys.argv[1]))
    (out/"forensics_near.json").write_text(json.dumps(r,indent=2)+"\n")
    for k,v in r.items():
        print(k,len(v["nearest_at_most_five_bits"]),v["nearest_hamming_distance_counts"])
