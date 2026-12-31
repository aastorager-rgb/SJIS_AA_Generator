"""Explicit structure, fine-detail and continuous-tone channels."""
import cv2,numpy as np

def separate(binary,rgb,roi,row_height):
    b=np.uint8(binary>0);n,lab,stats,_=cv2.connectedComponentsWithStats(b,8)
    keep=np.zeros(n,np.uint8);protected_ids=set(np.unique(lab[roi.astype(bool)]))
    for i in range(1,n):
        x,y,w,h,area=stats[i]
        # Long strokes and all manually protected pixels remain structural.
        if max(w,h)>=max(5,row_height//2) or area>=row_height or i in protected_ids:keep[i]=1
    structure=keep[lab]*255;details=np.where((b>0)&(structure==0),255,0).astype(np.uint8)
    gray=cv2.cvtColor(cv2.resize(rgb,(b.shape[1],b.shape[0])),cv2.COLOR_RGB2GRAY)
    smooth=cv2.GaussianBlur(gray,(0,0),max(2,row_height/3))
    tone=np.float32(255-smooth)/255
    # Fill-only tone is prohibited close to either structural or fine feature strokes.
    protected=cv2.dilate(np.uint8((b>0)|roi),np.ones((5,5),np.uint8))>0
    return structure,details,tone,protected
