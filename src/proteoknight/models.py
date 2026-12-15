"""Neural model factory matching the E3/E5 architecture choices."""
import torch
from torch import nn

class OneHotCNN(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.conv=nn.Conv1d(20,256,kernel_size=7,padding=3)
        self.head=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,k))
    def forward(self,x,lengths):
        z=self.conv(x).relu()
        mask=torch.arange(z.shape[-1],device=z.device)[None,:]<lengths[:,None]
        return self.head(z.masked_fill(~mask[:,None,:],float("-inf")).amax(-1))

def build_model(architecture, num_classes, pretrained=False):
    if architecture=="onehot":
        if pretrained: raise ValueError("One-hot CNN has no pretrained weights")
        return OneHotCNN(num_classes)
    if architecture=="googlenet":
        from torchvision.models import googlenet,GoogLeNet_Weights
        if pretrained:
            m=googlenet(weights=GoogLeNet_Weights.IMAGENET1K_V1,dropout=.2)
            m.transform_input=False; m.aux_logits=False; m.aux1=None; m.aux2=None
        else:
            m=googlenet(weights=None,aux_logits=False,dropout=.2,transform_input=False,init_weights=False)
        m.fc=nn.Linear(m.fc.in_features,num_classes)
        return m
    if architecture=="efficientnet_v2_s":
        from torchvision.models import efficientnet_v2_s,EfficientNet_V2_S_Weights
        m=efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None,dropout=.2)
        m.classifier[1]=nn.Linear(m.classifier[1].in_features,num_classes)
        return m
    raise ValueError(f"Unknown architecture: {architecture}")
