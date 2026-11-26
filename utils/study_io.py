"""File and provenance helpers shared by the sampling studies."""

import csv
import gc
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def metadata():
    sources=[ROOT/'example_inc/compare_two_plane_subsampling_study.py',ROOT/'optics/tile_grid_propagation.py',ROOT/'optics/shifted_asm.py',
             ROOT/'optics/incoherent_subsampled.py',ROOT/'optics/propagation.py']
    return dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                git_status=subprocess.check_output(['git','status','--short'],text=True),
                source_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                environment=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
                cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip())


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def stamp():return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def read(path):return json.loads(path.read_text())


def status(root, stage, **extra):
    save(root/'status.json', dict(stage=stage, updated_utc=stamp(), pid=os.getpid(), **extra))


def load_curve(path, cap, propagations_per_update, seconds_proxy=None):
    with (path/'history.csv').open() as f:rows=list(csv.DictReader(f))
    rows=[q for q in rows if int(q['updates']) <= cap]
    out=[]
    for q in rows:
        step=int(q['updates']); secs=q.get('training_seconds')
        out.append(dict(updates=step,eval_mse=float(q['eval_mse']),intensity_ratio=float(q['intensity_ratio']),
            training_seconds=float(secs) if secs else (step*seconds_proxy if seconds_proxy else None),
            cumulative_propagations=step*propagations_per_update,
            learning_rate=float(q['learning_rate']),time_estimated=not bool(secs)))
    assert out[-1]['updates'] == cap
    return out


def copy_to_drive(root, *, destination_parent_name=None):
    """Use the active Windows G: mount; never create a substitute /mnt/g tree."""
    status(root,'copying_final_results_to_drive')
    runtime='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1118-904-0_26.1118.904.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
    winroot=subprocess.check_output(['wslpath','-w',str(root)],text=True).strip()
    if destination_parent_name is not None:
        if destination_parent_name in ('.','..') or '/' in destination_parent_name or '\\' in destination_parent_name:
            raise ValueError('Drive parent must be a single experiment folder name')
    code='''from pathlib import Path
import hashlib,json,shutil
r=Path(ROOT_LITERAL)
parent=Path('G:/マイドライブ/堀崎研/incoherent_cgh/experiments')
if not parent.is_dir():raise RuntimeError('Google Drive G: is not mounted; no replacement folder created')
d=parent/r.name
files=[]
for p in r.rglob('*'):
 if not p.is_file() or '_checkpoints' in p.parts or p.name in ('run.log','status.json','.run.lock','drive_copy.ps1','drive_copy.py','drive_copy_status.json') or p.suffix=='.tmp':continue
 rel=p.relative_to(r);out=d/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 if hashlib.sha256(out.read_bytes()).hexdigest()!=h:raise RuntimeError('Drive copy hash mismatch')
 files.append(dict(path=rel.as_posix(),bytes=p.stat().st_size,sha256=h))
s=dict(local_copy='verified SHA256',cloud_sync='not verified by background process; Drive API verification requires a later connected check',files=files,destination=str(d))
(r/'drive_copy_status.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copyfile(r/'drive_copy_status.json',d/'drive_copy_status.json')
'''.replace('ROOT_LITERAL',repr(winroot))
    if destination_parent_name is not None:
        code=code.replace("if not parent.is_dir():",'parent=parent/'+repr(destination_parent_name)+"\nif not parent.is_dir():")
    script=root/'drive_copy.py';script.write_text(code,encoding='utf-8')
    winscript=subprocess.check_output(['wslpath','-w',str(script)],text=True).strip()
    ps="& '"+runtime+"' '"+winscript.replace("'","''")+"'; exit $LASTEXITCODE"
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],capture_output=True,text=True)
    if result.returncode:
        save(root/'drive_copy_status.json',dict(local_copy='failed',cloud_sync='not verified',error=result.stdout+result.stderr))
        raise RuntimeError('Final Drive copy failed; local results retained')


def cuda_sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(device):
    if device.type == 'cuda':torch.cuda.synchronize(device)


def release(device):
    gc.collect()
    if device.type == 'cuda':torch.cuda.empty_cache()
