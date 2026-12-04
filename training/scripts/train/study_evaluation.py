"""Retrospective trial-level symptom-burden comparison using measured field observations.

For each plot, normalize its observed follow-up to [0,1]. Interpolate the observed
severity fraction on an 11-point grid within that follow-up only. Average plots
within each trial and arm, then give trials equal weight. Leave one trial out
to assess reconstruction by the remaining trials. Bands resample whole trials.
This evaluates descriptive symptom trajectories, not intervention efficacy.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    plots=defaultdict(lambda:defaultdict(list))
    skipped=0
    with a.records.open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            try:
                v=float(row['Value'])/100
                day=date.fromisoformat(row['Date']).toordinal()
                arm={'0':'treated','1':'untreated'}[row['Untreated']]
                if not 0<=v<=1:
                    raise ValueError('Invalid severity')
            except (ValueError,KeyError):
                skipped+=1
                continue
            # Trial and plot numbers recur at different locations and in different years.
            site_season='|'.join((row['Country'],row['Latitude'],row['Longitude'],row['Date'][:4]))
            plots[(site_season,row['Trial'],row['Plot'],row['Treatment'],arm)][day].append(v)
    grid=np.linspace(0,1,11)
    studies=defaultdict(list)
    for (site_season,trial,plot,treatment,arm),visits in plots.items():
        days=sorted(visits)
        if len(days)>1:
            studies[arm,site_season].append(np.interp(days[0]+grid*(days[-1]-days[0]),days,
                                                [np.mean(visits[d]) for d in days]))
    a.output.mkdir(parents=True,exist_ok=True)
    out={'skipped_rows':skipped,'followup_fraction':grid.tolist(),'arms':{}}
    with a.records.open('rb') as f:
        out['source_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    rng=np.random.default_rng(417)
    image=Image.new('RGB',(700,400),'white')
    draw=ImageDraw.Draw(image)
    draw.text((40,8),'Observed trial means by fraction of follow-up',fill='black')
    draw.line([(50,45),(50,350),(660,350)],fill='black')
    draw.text((2,45),'100%',fill='black')
    draw.text((20,340),'0%',fill='black')
    draw.text((50,365),'First observation',fill='black')
    draw.text((540,365),'Last observation',fill='black')
    for arm,color in [('untreated','brown'),('treated','navy')]:
        ids=sorted(t for s,t in studies if s==arm)
        if len(ids)<2:
            raise ValueError('At least two independent trial IDs needed per arm')
        curves=np.stack([np.mean(studies[arm,t],axis=0) for t in ids])
        held=(curves.sum(0)-curves)/(len(ids)-1)
        error=held-curves
        boot=curves[rng.integers(0,len(ids),(1000,len(ids)))].mean(axis=1)
        mean=curves.mean(0)
        out['arms'][arm]=dict(site_seasons=ids,plots=sum(len(studies[arm,t]) for t in ids),
                mean=mean.tolist(),trial_bootstrap_90pct=np.quantile(boot,[.05,.95],axis=0).tolist(),
                held_trial_mae=float(abs(error).mean()),held_trial_rmse=float((error**2).mean()**.5))
        draw.line([(50+int(t*600),350-int(v*300)) for t,v in zip(grid,mean)],fill=color,width=3)
        draw.text((480 if arm=='treated' else 560,25),arm,fill=color)
    image.save(a.output/'observed-progression.png')
    (a.output/'retrospective.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
