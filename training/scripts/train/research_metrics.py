"""Plot logged training curves or score a reviewed factual question set with exact answer aliases."""
import argparse
import json
import re
import sys
from pathlib import Path
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from phytosim.inference import Predictor
from phytosim.validation import file_hash


def normalize(s):
    return ' '.join(re.findall(r'\w+',s.casefold()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    curve=sub.add_parser('curves')
    curve.add_argument('--metrics',type=Path,required=True)
    fact=sub.add_parser('facts')
    fact.add_argument('--checkpoint',type=Path,required=True)
    fact.add_argument('--questions',type=Path,required=True)
    for cmd in (curve,fact):
        cmd.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.mode=='curves':
        rows=[json.loads(r) for r in a.metrics.read_text().splitlines()]
        maximum=max(r[s]['loss'] for r in rows for s in ('train','val')) or 1.
        image=Image.new('RGB',(800,420),'white')
        draw=ImageDraw.Draw(image)
        draw.text((25,10),f'Loss by epoch (vertical range 0 to {maximum:.3g})',fill='black')
        for split,col,x in [('train','navy',480),('val','brown',575)]:
            pts=[(40+int(i*715/max(1,len(rows)-1)),370-int(320*r[split]['loss']/maximum)) for i,r in enumerate(rows)]
            draw.text((x,10),split,fill=col)
            if len(pts)>1:
                draw.line(pts,fill=col,width=3)
            for x,y in pts:
                draw.ellipse((x-2,y-2,x+2,y+2),fill=col)
        image.save(a.output)
        return
    model=Predictor(a.checkpoint)
    rows=[]
    for line in a.questions.read_text(encoding='utf8').splitlines():
        q=json.loads(line)
        if not q.get('source') or not q.get('answers') or not isinstance(q['answers'],list):
            raise ValueError('Factual evaluation needs source and reviewed short answer aliases')
        if q.get('evidences'):
            answer=model.complete_with_evidence(q['question'],q['evidences'])['answer']
        else:
            answer=model.complete(q['question'])
        rows.append(dict(id=q['id'],prediction=answer,source=q['source'],
                         correct=normalize(answer or '') in [normalize(s) for s in q['answers']]))
    if not rows:
        raise ValueError('Empty evaluation set')
    a.output.write_text(json.dumps(dict(short_answer_exact_match=sum(r['correct'] for r in rows)/len(rows),
                        questions_sha256=file_hash(a.questions),checkpoint_sha256=file_hash(a.checkpoint),rows=rows),indent=2))


if __name__=='__main__':
    main()
