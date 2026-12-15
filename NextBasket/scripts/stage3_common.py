"""Stage 3 Python 3.10 environment; isolated CUDA wheels and shared evaluation."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps_stage3'))
import os
os.environ.setdefault('HF_HOME',str(ROOT/'models/.cache'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import hashlib
import json
import random
import platform
import numpy as np
import pandas as pd
import torch

CFG=json.loads((ROOT/'configs/stage3.json').read_text(encoding='utf-8'))
OUT=ROOT/'outputs/stage3'
REPORT=ROOT/'reports/stage3'
for p in [OUT,REPORT]:
    p.mkdir(parents=True,exist_ok=True)

def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def setup():
    torch.set_num_threads(4)
    random.seed(CFG['seed']);np.random.seed(CFG['seed']);torch.manual_seed(CFG['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG['seed'])
        torch.backends.cudnn.benchmark=False
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def environment():
    return {'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
        'pandas':pd.__version__,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'cuda_runtime':torch.version.cuda}

def verify_inputs(paths):
    frozen=json.loads((ROOT/'data/frozen_manifest.json').read_text(encoding='utf-8'))
    expected={x['path']:x['sha256'] for x in frozen['files']}
    result=[]
    for p in paths:
        digest=sha(ROOT/p)
        assert digest==expected[p],f'Frozen input changed: {p}'
        result.append({'path':p,'sha256':digest})
    return result
