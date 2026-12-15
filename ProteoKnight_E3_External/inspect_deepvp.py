"""Extract architecture metadata only, without importing Keras or reading weight arrays."""
import argparse, json, pathlib, hashlib
import h5py
p=argparse.ArgumentParser()
p.add_argument('--binary',required=True)
p.add_argument('--multi',required=True)
p.add_argument('--out',required=True)
a=p.parse_args()
out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=False)
for task,fn in [('binary',a.binary),('multi',a.multi)]:
    f=pathlib.Path(fn)
    def attr(h,k):
        v=h.attrs.get(k)
        if v is None: return None
        return v.decode('utf-8') if isinstance(v,bytes) else str(v)
    with h5py.File(f,'r') as h:
        cfg=attr(h,'model_config'); tr=attr(h,'training_config')
        if cfg is None: raise ValueError(f'{f}: no model_config in HDF5')
        meta=dict(task=task,model_config=json.loads(cfg),training_config=json.loads(tr) if tr else None,
                  keras_version=attr(h,'keras_version'),backend=attr(h,'backend'),size_bytes=f.stat().st_size)
    hh=hashlib.sha256()
    with f.open('rb') as fp:
        for b in iter(lambda:fp.read(1024*1024),b''): hh.update(b)
    meta['sha256']=hh.hexdigest()
    (out/f'{task}.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(task,'metadata saved',flush=True)
