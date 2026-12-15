"""Models for E3; no checkpoint from protein data is used for initialization."""
import numpy as np
import torch
from torch import nn
from PIL import Image
AA='ACDEFGHIKLMNPQRSTVWY'
class Dataset(torch.utils.data.Dataset):
    def __init__(self,method,folder,indices,y,seqs):
        self.method=method; self.folder=folder; self.indices=indices; self.y=y; self.arr=None; self.tokens=None
        if seqs is not None:
            self.tokens=[np.fromiter((AA.index(c) for c in s),dtype=np.uint8) for s in seqs]
        if method=='kmer':
            from e3 import kfeat
            self.features=np.stack([kfeat(s) for s in seqs]); self.tokens=None
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        j=self.indices[i]; y=int(self.y[i]); m=self.method
        if m=='onehot': return torch.from_numpy(self.tokens[j].astype(np.int64)),y
        if m=='kmer': return torch.from_numpy(self.features[j]),y
        if self.arr is None: self.arr=np.load(self.folder/f'{m}.npy',mmap_mode='r')
        a=self.arr[j]
        if m=='fcgr':
            # Preserve counts in cache. For CNN only, per-image peak scale then float bilinear.
            a=a.astype(np.float32)/max(1,float(a.max())); a=np.array(Image.fromarray(a).resize((224,224),Image.Resampling.BILINEAR)); x=torch.from_numpy(a).unsqueeze(0).expand(3,-1,-1)
        elif m=='knight': x=torch.from_numpy(a.copy()).permute(2,0,1).float()/255
        else: x=torch.from_numpy(a.copy()).unsqueeze(0).expand(3,-1,-1).float()/255
        return (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None],y

def collate(batch):
    seq,y=zip(*batch); lengths=torch.tensor([len(s) for s in seq]); padded=nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=20)
    x=torch.nn.functional.one_hot(padded,num_classes=21)[...,:20].float().transpose(1,2).contiguous()
    return (x,lengths),torch.tensor(y)

class OneHotCNN(nn.Module):
    def __init__(self,k):
        super().__init__(); self.conv=nn.Conv1d(20,256,kernel_size=7,padding=3); self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,k))
    def forward(self,x,lengths):
        z=self.conv(x).relu(); mask=torch.arange(z.shape[-1],device=z.device)[None,:]<lengths[:,None]; z=z.masked_fill(~mask[:,None,:],float('-inf')).amax(-1); return self.head(z)

def make_model(method,k,pretrained):
    if method=='onehot': return OneHotCNN(k)
    from torchvision.models import googlenet,GoogLeNet_Weights
    if pretrained:
        # torchvision requires aux_logits=True when loading weights; remove aux heads afterward.
        m=googlenet(weights=GoogLeNet_Weights.IMAGENET1K_V1,dropout=.2)
        m.transform_input=False; m.aux_logits=False; m.aux1=None; m.aux2=None
    else: m=googlenet(weights=None,aux_logits=False,dropout=.2,transform_input=False,init_weights=False)
    m.fc=nn.Linear(m.fc.in_features,k); return m
