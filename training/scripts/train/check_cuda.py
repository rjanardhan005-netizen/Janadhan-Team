"""Verify the wheel, driver, CUDA kernel execution and vision native operators."""
import argparse
import hashlib
import json
import platform
import socket
import subprocess
from pathlib import Path
import torch
import torchvision

if not torch.cuda.is_available():
    raise SystemExit('The installed PyTorch and NVIDIA driver do not expose CUDA')
boxes=torch.tensor([[0.,0.,1.,1.]],device='cuda')
assert torchvision.ops.nms(boxes,torch.ones(1,device='cuda'),.5).item()==0
print(torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.get_device_name())
parser=argparse.ArgumentParser()
parser.add_argument('--receipt',type=Path)
parser.add_argument('--lock',type=Path)
args=parser.parse_args()
if args.receipt:
    if (str(torch.__version__),str(torchvision.__version__),torch.version.cuda)!=('2.5.1+cu121','0.20.1+cu121','12.1'):
        raise SystemExit('Unexpected CUDA package versions')
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip()
    receipt=dict(host=socket.gethostname(),python=platform.python_version(),machine=platform.machine(),
                 torch=str(torch.__version__),torchvision=str(torchvision.__version__),cuda=torch.version.cuda,
                 driver=driver,gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),
                 cuda_nms_passed=True)
    if args.lock:
        receipt['lock_sha256']=hashlib.sha256(args.lock.read_bytes()).hexdigest()
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    args.receipt.write_text(json.dumps(receipt,indent=2))
