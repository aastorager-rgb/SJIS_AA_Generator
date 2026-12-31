"""Local inference for Chan et al., Informative Drawings (CVPR 2022).
Architecture compatible with the authors' public three-residual-block checkpoints.
See THIRD_PARTY_INFORMATIVE_DRAWINGS_LICENSE.txt.
"""
import threading,hashlib
from pathlib import Path
import numpy as np
import cv2
import torch
from torch import nn

class ResidualBlock(nn.Module):
    def __init__(self,n):
        super().__init__();self.conv_block=nn.Sequential(nn.ReflectionPad2d(1),nn.Conv2d(n,n,3),nn.InstanceNorm2d(n),nn.ReLU(True),nn.ReflectionPad2d(1),nn.Conv2d(n,n,3),nn.InstanceNorm2d(n))
    def forward(self,x):return x+self.conv_block(x)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model0=nn.Sequential(nn.ReflectionPad2d(3),nn.Conv2d(3,64,7),nn.InstanceNorm2d(64),nn.ReLU(True))
        self.model1=nn.Sequential(nn.Conv2d(64,128,3,2,1),nn.InstanceNorm2d(128),nn.ReLU(True),nn.Conv2d(128,256,3,2,1),nn.InstanceNorm2d(256),nn.ReLU(True))
        self.model2=nn.Sequential(*[ResidualBlock(256) for _ in range(3)])
        self.model3=nn.Sequential(nn.ConvTranspose2d(256,128,3,2,1,output_padding=1),nn.InstanceNorm2d(128),nn.ReLU(True),nn.ConvTranspose2d(128,64,3,2,1,output_padding=1),nn.InstanceNorm2d(64),nn.ReLU(True))
        self.model4=nn.Sequential(nn.ReflectionPad2d(3),nn.Conv2d(64,1,7),nn.Sigmoid())
    def forward(self,x):return self.model4(self.model3(self.model2(self.model1(self.model0(x)))))

_models={};_lock=threading.Lock()
def infer(rgb,style=1,max_side=640):
    path=Path(__file__).parent/'models'/('model2.pth' if style==2 else 'model.pth')
    if not path.exists():raise FileNotFoundError(f'사진 모델 가중치가 없습니다: {path}')
    with _lock:
        if style not in _models:
            net=Generator();net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));net.eval();_models[style]=net
        h,w=rgb.shape[:2];scale=min(1,max_side/max(h,w));ww=max(16,int(round(w*scale/4))*4);hh=max(16,int(round(h*scale/4))*4)
        a=cv2.resize(rgb,(ww,hh),interpolation=cv2.INTER_AREA);x=torch.from_numpy(a.transpose(2,0,1).copy()).float()[None]/255
        with torch.inference_mode():result=_models[style](x)[0,0].numpy()
    return np.uint8(np.clip(result,0,1)*255)
