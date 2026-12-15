"""Preprocessing and optional on-disk, content-addressed per-sequence image cache."""
import os
import tempfile
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image, __version__ as pillow_version
from .encoding import AA, KnightEncoder, EncoderConfig, clean
import torch
from torch.utils.data import Dataset, DataLoader

MEAN=torch.tensor([.485,.456,.406])[:,None,None]
STD=torch.tensor([.229,.224,.225])[:,None,None]

class Features:
    def __init__(self,config,cache=None):
        self.config=config; self.encoder=KnightEncoder(EncoderConfig(**config["encoder"]))
        self.cache=Path(cache).resolve() if cache else None
        if self.cache:
            # Cache is disposable, not authoritative evidence. Version and renderer hash in key.
            renderer=Path(__file__).with_name("encoding.py").read_bytes()
            self.cache=self.cache/hashlib.sha256(renderer+pillow_version.encode()+self.encoder.config.fingerprint().encode()).hexdigest()
            self.cache.mkdir(parents=True,exist_ok=True)
    def image(self,s):
        s=clean(s)
        if not self.cache: return np.array(self.encoder.resized(s))
        key=hashlib.sha256(s.encode()).hexdigest()
        folder=self.cache/key[:2]; folder.mkdir(exist_ok=True)
        path=folder/(key+".npy")
        if path.exists():
            a=np.load(path,allow_pickle=False)
            if a.shape!=(224,224,3) or a.dtype!=np.uint8: raise ValueError(f"Invalid cache: {path}")
            return a
        a=np.array(self.encoder.resized(s))
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
            tmp=Path(f.name)
            try:
                np.save(f,a,allow_pickle=False); f.flush()
            except BaseException:
                tmp.unlink(missing_ok=True); raise
        try: os.replace(tmp,path)
        finally: tmp.unlink(missing_ok=True)
        return a
    def __call__(self,s):
        if self.config["architecture"]=="onehot":
            return torch.tensor([AA.index(c) for c in clean(s)],dtype=torch.long)
        x=torch.from_numpy(self.image(s)).permute(2,0,1).float()/255
        return (x-MEAN)/STD

class ProteinDataset(Dataset):
    def __init__(self,seqs,ys,config,cache=None):
        self.seqs=list(seqs); self.ys=list(ys); self.features=Features(config,cache)
    def __len__(self): return len(self.ys)
    def __getitem__(self,i): return self.features(self.seqs[i]),int(self.ys[i])

def collate(batch):
    seq,y=zip(*batch)
    lengths=torch.tensor([len(s) for s in seq])
    padded=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=20)
    x=torch.nn.functional.one_hot(padded,num_classes=21)[...,:20].float().transpose(1,2).contiguous()
    return (x,lengths),torch.tensor(y)

def loader(ds,config,shuffle=False):
    workers=config["workers"]
    return DataLoader(ds,batch_size=config["batch"],shuffle=shuffle,num_workers=workers,
        generator=torch.Generator().manual_seed(config["seed"]),persistent_workers=workers>0,
        pin_memory=config["device"]=="cuda",**({"prefetch_factor":1} if workers else {}),
        collate_fn=collate if config["architecture"]=="onehot" else None)

def forward(m,x,device):
    if isinstance(x,(tuple,list)): return m(*(v.to(device,non_blocking=True) for v in x))
    return m(x.to(device,non_blocking=True))
