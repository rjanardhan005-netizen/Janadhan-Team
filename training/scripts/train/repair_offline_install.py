"""Repair only incomplete locked distributions after an interrupted offline pip install."""
import argparse
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('wheelhouse',type=Path)
    args=p.parse_args()
    repairs=[]
    for raw in (args.wheelhouse/'requirements.lock').read_text(encoding='utf-8-sig').splitlines():
        line=raw.partition('#')[0].strip()
        if not line:
            continue
        spec=line.split()[0]
        name,version=spec.split('==')
        try:
            dist=metadata.distribution(name)
        except metadata.PackageNotFoundError:
            repairs.append(line)
            continue
        if dist.version!=version or not dist.files:
            repairs.append(line)
            continue
        for record in dist.files:
            if record.hash is None or record.size is None or record.suffix in ('.pyc','.pyo'):
                continue
            target=dist.locate_file(record)
            if not target.is_file() or target.stat().st_size!=record.size:
                print('Repairing',name,'after incomplete install:',record,flush=True)
                repairs.append(line)
                break
    if repairs:
        with tempfile.TemporaryDirectory() as folder:
            repair=Path(folder)/'repair.lock'
            repair.write_text('\n'.join(repairs)+'\n',encoding='ascii')
            subprocess.run([sys.executable,'-m','pip','--isolated','--disable-pip-version-check',
                'install','--no-index','--no-deps','--force-reinstall','--require-hashes',
                '--find-links',str(args.wheelhouse),'-r',str(repair)],check=True)


if __name__=='__main__':
    main()
