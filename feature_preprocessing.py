"""Independent feature detail evidence, extracted before downsampling.

Only elongated filled dark grooves replace edge loops; circular iris outlines
are never removed simply because they contain a hole.
"""
import cv2
import numpy as np
from line_preprocessing import dark_ridges,hysteresis
from feature_metrics import topology

def restore_details(rgb,binary,semantic_mask,detail_mask,p,thin,cancel=lambda:False):
    h,w=binary.shape;out=binary.copy();layer=np.zeros_like(binary);records=[]
    if p['feature_preprocess']=='끄기':return out,layer,records
    sem=cv2.resize(semantic_mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST) if semantic_mask is not None else np.zeros_like(binary)
    if sem.max(initial=0)<=1:sem=sem*255
    explicit=cv2.resize(detail_mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST) if detail_mask is not None else np.zeros_like(binary)
    region=(sem>=192) if p['preprocess_scope']=='눈·입 자동' else (explicit>=240)
    region|=explicit>=240;region[(explicit>0)&(explicit<240)]=False
    n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(region),8)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    if p['feature_preprocess']=='유형별 자동' and float((gray>245).mean())>.7 and float((rgb.max(2)-rgb.min(2)<8).mean())>.98:
        return out,layer,[dict(applied=False,reason='밝은 무채색 선화는 기존 중심선 유지',method='유형별 자동')]
    for i in range(1,n):
        if cancel():raise InterruptedError()
        x,y,bw,bh,area=stats[i].tolist();margin=4
        x0=max(0,x-margin);y0=max(0,y-margin);x1=min(w,x+bw+margin);y1=min(h,y+bh+margin)
        sx0=int(np.floor(x0*gray.shape[1]/w));sy0=int(np.floor(y0*gray.shape[0]/h));sx1=int(np.ceil(x1*gray.shape[1]/w));sy1=int(np.ceil(y1*gray.shape[0]/h))
        # Fixed 3x AA sampling, sourced directly from the original pixels.
        scale=3;size=((x1-x0)*scale,(y1-y0)*scale)
        original=gray[sy0:sy1,sx0:sx1]
        hi=cv2.resize(original,size,interpolation=cv2.INTER_AREA if original.shape[0]>size[1] else cv2.INTER_CUBIC)
        smooth=cv2.bilateralFilter(hi,5,20,3)
        response=cv2.morphologyEx(smooth,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19)))
        strength=float(p['feature_detail_threshold'])
        filled=hysteresis(response,strength,.55)
        ridges=dark_ridges(smooth,1.1,max(12,strength*2))
        if p['feature_preprocess'] in ['원본 중심선','유형별 자동']:high=thin(filled)
        else:high=np.maximum(thin(filled),ridges)
        # Area projection followed by thinning, not Canny on a synthetic drawing.
        projected=cv2.resize(high,((x1-x0),(y1-y0)),interpolation=cv2.INTER_AREA)
        candidate=thin(np.uint8(projected>=15)*255)
        local=labels[y0:y1,x0:x1]==i;base=out[y0:y1,x0:x1].copy()
        # Replace, rather than union with the old double edges inside the ROI.
        before_count=int((base[local]>0).sum());after_count=int((candidate[local]>0).sum())
        enough=after_count>=3
        confidence_reason='원본 중심선 후보 적용' if enough else '후보 획 부족'
        if p['feature_preprocess']=='유형별 자동' and before_count>=5 and not .6<=after_count/before_count<=2.5:
            enough=False;confidence_reason='자동 보호: 획이 급감하거나 과밀해 기존 선 유지'
        if enough:out[y0:y1,x0:x1][local]=candidate[local]
        layer[y0:y1,x0:x1][local]=candidate[local]
        records.append(dict(roi=[x,y,bw,bh],source_pixels=[sx1-sx0,sy1-sy0],working_scale=scale,
                            before_ink=int((base[local]>0).sum()),after_ink=int((out[y0:y1,x0:x1][local]>0).sum()),
                            before_topology=topology((base>0)&local),after_topology=topology((out[y0:y1,x0:x1]>0)&local),
                            applied=enough,reason=confidence_reason,method=p['feature_preprocess']))
    return out,layer,records

def collapse_groove_loops(binary,rgb,protected,thin):
    """Collapse narrow elongated edge enclosures only with interior dark support."""
    out=binary.copy();gray=cv2.cvtColor(cv2.resize(rgb,(binary.shape[1],binary.shape[0])),cv2.COLOR_RGB2GRAY)
    inv=np.uint8(binary==0);n,labels,stats,_=cv2.connectedComponentsWithStats(inv,connectivity=4);count=0
    border=set(np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]]).tolist())
    for i in range(1,n):
        x,y,w,h,area=stats[i].tolist()
        if i in border or area<2 or area>512:continue
        hole=labels==i;yy,xx=np.where(hole)
        sides=sorted(cv2.minAreaRect(np.column_stack([xx,yy]).astype(np.float32))[1])
        if sides[0]>6 or sides[1]<3*max(1,sides[0]):continue
        region=cv2.dilate(np.uint8(hole),np.ones((3,3),np.uint8))>0
        if (protected&region).any():continue
        outer=cv2.dilate(np.uint8(region),np.ones((5,5),np.uint8))>0;ring=outer&~region
        if not ring.any() or float(gray[hole].mean())>float(gray[ring].mean())-5:continue
        filled=np.uint8(region&(hole|(binary>0)))*255;center=thin(filled)
        out[region]=center[region];count+=1
    return out,count
