#!/usr/bin/env python3
"""Read-only E1/E3 integrity checks and small source handoff for E5."""
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

EXPECTED={'e3.py':'05668c0f40ee525542682926894da24097d7b10ab1e5ec57f9e40e944919105d','e2_encoders.py':'16cf4496107ec996670194d79295b52fa37c6f843b1b7465a38744a86efd0c46','fcgr.R':'2a9ea42a5bdeea17bfc6e624f379ff6e3cf623a9147cfe37a9ecf4983d97e26e','model.py':'189457a95b48ab1b97e0bb9ba8d819c56efbd19650eb95d745b6a01c777f9097'}
FROZEN_SHA='c2306b4fd243f2501e8af259d4cc0be8cc1fe1eff19a19511ab7b0d1ededf237'
SOURCE_SHA='4f14cc911292debb7f3d292f7bee0998e195a852a0fedd05d9a2cf3b9f95152e'
LOCK_SHA='47d260abce1a67a80d883b3390312496f80b21d7593ea57bee0ebba40a7d262f'
TASKS=('binary','multi'); SEEDS=(42,43,44)
def require(condition,msg):
    if not condition: raise RuntimeError(msg)
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(path): return json.loads(path.read_text())
def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='e5_preflight_v1'); a=p.parse_args()
    root=Path.cwd(); out=(root/a.out).resolve(); require(out.parent==root and out.name.startswith('e5_preflight_'),'Choose a new e5_preflight_* directory in project root'); require(not out.exists(),'Output exists; use a new directory')
    archive=root/(out.name+'.zip'); require(not archive.exists(),'Archive already exists')
    require(Path(sys.prefix).resolve()==(root/'.venv').resolve(),'Activate existing project .venv first')
    frozen=root/'e1_run_v3/frozen'; e3=root/'ProteoKnight_E3'; source=root/'ProteoKnight-main/Dataset_Creation/SequenceEncoder.py'
    require(sha(frozen/'SHA256SUMS.json')==FROZEN_SHA,'Unexpected E1 manifest hash'); subprocess.run([sys.executable,str(frozen/'pipeline.py'),'check','--frozen',str(frozen)],check=True)
    for name,h in EXPECTED.items(): require(sha(e3/name)==h,f'E3 code mismatch: {name}')
    require(sha(source)==SOURCE_SHA,'Knight source mismatch'); lock=root/'E3_locked_models_v1.sha256'; require(sha(lock)==LOCK_SHA,'E3 lock mismatch')
    hashes={l.split(maxsplit=1)[1].strip():l.split()[0] for l in lock.read_text().splitlines() if l.strip()}
    files=[e3/n for n in EXPECTED]+[source,lock]; controls=[]
    for task in TASKS:
        for seed in SEEDS:
            name=f'{task}_knight_ordinary_{seed}'; d=root/'e3_run_v1/train'/name
            for n in ('best.pt','config.json','complete.json'):
                f=d/n; require(sha(f)==hashes[str(f.relative_to(root))],f'Control hash mismatch: {f}')
            cfg=read(d/'config.json'); require(cfg['task']==task and cfg['seed']==seed and cfg['method']=='knight' and cfg['pretrained'] is True and cfg['weighted'] is False and cfg['epochs']==25 and cfg['batch']==32 and cfg['lr']==.0001 and cfg['code']==EXPECTED and cfg['frozen']==FROZEN_SHA,f'Control config mismatch: {name}')
            for n in ('config.json','complete.json','history.tsv','model_info.json','class_weights.json'):
                f=d/n; require(f.is_file(),f'Missing control evidence: {f}'); files.append(f)
            controls.append({'name':name,'checkpoint_sha256':hashes[str((d/'best.pt').relative_to(root))],'complete':read(d/'complete.json')})
            print('Control PASS',name,flush=True)
    import numpy as np, PIL, torch, torchvision
    require(torch.__version__=='2.10.0+cu128' and torchvision.__version__=='0.25.0+cu128','Torch/torchvision version differs from E3'); require(np.__version__=='2.5.5' and PIL.__version__=='13.0.0','NumPy/Pillow differs from E3'); require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(),'CUDA BF16 unavailable')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        x=torch.ones((64,64),device='cuda'); y=x@x
    torch.cuda.synchronize(); require(y.dtype==torch.bfloat16 and float(y[0,0])==64,'BF16 smoke test failed')
    caches=[]
    for split in ('train','validation'):
        d=root/'e3_cache_v1'/split; meta=read(d/'complete.json'); require(meta['frozen']==FROZEN_SHA and meta['source']==SOURCE_SHA and all(EXPECTED[k]==h for k,h in meta['code'].items()),f'Cache provenance mismatch {split}')
        for n in ('ids.json','knight.npy'): require(sha(d/n)==meta['files'][n],f'Cache hash mismatch {split}/{n}')
        ids=read(d/'ids.json'); expected=set()
        for task in TASKS:
            with (frozen/f'dataset/{task}_{split}.tsv').open() as f: expected.update(r['sequence_id'] for r in csv.DictReader(f,delimiter='\t'))
        require(len(ids)==len(set(ids)) and set(ids)==expected,f'Cache IDs mismatch {split}')
        arr=np.load(d/'knight.npy',mmap_mode='r'); require(arr.dtype==np.uint8 and arr.shape in ((len(ids),224,224,3),(len(ids),3,224,224)),f'Cache shape mismatch {split}: {arr.shape}')
        caches.append({'split':split,'shape':list(arr.shape),'dtype':str(arr.dtype),'knight_sha256':meta['files']['knight.npy']}); files.extend([d/'complete.json',d/'ids.json']); print('Cache PASS',split,flush=True)
    out.mkdir(); report={'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'torchvision':torchvision.__version__,'numpy':np.__version__,'pillow':PIL.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,'cpu_threads':os.cpu_count(),'free_disk_bytes':shutil.disk_usage(root).free,'controls':controls,'caches':caches,'test_cache_checked':False,'status':'PASS'}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for name,cmd in [('trainer_help',[sys.executable,str(e3/'e3.py'),'train','--help']),('evaluate_help',[sys.executable,str(e3/'e3.py'),'evaluate','--help']),('pip_freeze',[sys.executable,'-m','pip','freeze']),('nvidia_smi',['nvidia-smi'])]:
        proc=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True); (out/(name+'.txt')).write_text(proc.stdout); require(proc.returncode==0,f'{name} failed; see {out}')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files: z.write(f,f.relative_to(root))
        for f in out.iterdir(): z.write(f,f.relative_to(root))
        z.write(Path(__file__), 'ProteoKnight_E5/preflight.py')
    print(json.dumps({k:v for k,v in report.items() if k not in ('controls','caches')},indent=2)); print('PREFLIGHT PASS:',archive,flush=True)
if __name__=='__main__': main()
