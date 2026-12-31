"""A small supervised context recommender; no remote inference."""
from pathlib import Path
import json,hashlib
import numpy as np
import cv2
import torch
from torch import nn

FEATURE_SIZE=(18,21)

def features_at(binary,positions,font_size=12,row_height=14):
    a=np.float32(binary>0)
    # Context is half a glyph before the cursor, 2.5 glyphs after, and three rows.
    out=[]
    yy,xx=np.mgrid[:21,:18].astype(np.float32)
    dx=(xx+.5)*(3*font_size/18)-font_size*.5
    dy=(yy+.5)*(3*row_height/21)-row_height
    for x,y in positions:
        patch=cv2.remap(a,dx+x,dy+y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        out.append(patch.reshape(-1))
    return np.asarray(out,np.float32).reshape(-1,378)

class ContextNet(nn.Module):
    def __init__(self,classes):
        super().__init__();self.layers=nn.Sequential(nn.Linear(378,192),nn.ReLU(),nn.Linear(192,classes))
    def forward(self,x):return self.layers(x)

class Recommender:
    def __init__(self,path):
        self.path=Path(path)
        data=np.load(self.path,allow_pickle=False)
        self.chars=data['chars'].tolist();self.model=ContextNet(len(self.chars))
        self.model.load_state_dict({k:torch.from_numpy(data[k]) for k in self.model.state_dict()});self.model.eval()
        self.digest=hashlib.sha256(self.path.read_bytes()).hexdigest()
    def predict(self,binary,y,font_size,row_height):
        feat=features_at(binary,[(x,y) for x in range(binary.shape[1])],font_size,row_height)
        with torch.no_grad():return torch.softmax(self.model(torch.from_numpy(feat)),dim=1).numpy()

def save_model(model,chars,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,chars=np.asarray(chars),**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
