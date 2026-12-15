"""Resume missing runs. Each worker gets a fresh RNG and CUDA context."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import argparse
from datetime import datetime

HERE = Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only-seed',type=int,choices=[650,651,652])
    args=parser.parse_args()
    for width, seed, names in [(5,650,('sasrec','semantic')),
                                (20,651,('semantic','random','sasrec')),
                                (20,652,('semantic','random','sasrec'))]:
        if args.only_seed and args.only_seed!=seed:
            continue
        folder = HERE/'runs'/f'h{width:02d}_s{seed}'
        folder.mkdir(exist_ok=True,parents=True)
        for model in names:
            record=folder/f'{model}_metrics.json'
            if record.exists():
                m=json.loads(record.read_text(encoding='utf-8'))
                assert m['checkpoint_sha256']==sha(folder/'checkpoints'/f'{model}.pt')
                assert m['prediction_sha256']==sha(folder/f'recommendation_{model}_validation.jsonl')
                assert m['checkpoint_reload_rankings_match']
                print('Reusing',folder.name,model,flush=True)
                continue
            cmd=[sys.executable,'-X','utf8','-u','-B',str(HERE/'train_variant.py'),
                 '--history',str(width),'--seed',str(seed),'--model',model]
            with (folder/f'{model}.log').open('a',encoding='utf-8') as log:
                print(datetime.now().isoformat(),cmd,sha(HERE/'train_variant.py'),file=log,flush=True)
                with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      encoding='utf-8',errors='replace') as proc:
                    for line in proc.stdout:
                        print(line,end='',file=log,flush=True)
                        if ' baskets ' not in line:
                            print(line,end='',flush=True)
                if proc.returncode:
                    raise SystemExit(proc.returncode)

if __name__=='__main__':
    main()
