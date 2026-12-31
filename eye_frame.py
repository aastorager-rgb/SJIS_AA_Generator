"""Estimate one similarity transform from two eye masks, never warp one eye alone."""
import cv2
import numpy as np
from eye_first import bank_for,candidates,scan

def geometry(binary,eye,mouth):
    n,lab,stats,centers=cv2.connectedComponentsWithStats(np.uint8(eye),8)
    ids=[i for i in range(1,n) if ((lab==i)&(binary>0)).sum()>=5]
    if len(ids)!=2:return None
    left,right=sorted(ids,key=lambda i:centers[i,0])
    a,b=centers[left],centers[right]
    d=float(np.linalg.norm(b-a))
    if d<5:return None
    mid=(a+b)/2;u=(b-a)/d;v=np.array([-u[1],u[0]])
    info=dict(eye_gap=d,angle=float(np.degrees(np.arctan2(*u[::-1]))),center=mid.tolist())
    y,x=np.where(mouth)
    if len(x):
        offset=np.array([x.mean(),y.mean()])-mid
        info.update(mouth_offset=float(offset@u/d),mouth_drop=float(offset@v/d))
    y,x=np.where(binary>0)
    dx=x-mid[0];dy=y-mid[1];across=dx*u[0]+dy*u[1];down=dx*v[0]+dy*v[1]
    lower=max(.6,info.get('mouth_drop',.4)+.12)
    mask=(abs(across)<d*.38)&(down>lower*d)&(down<d*1.9)
    if mask.any():
        profile=np.bincount(np.rint(down[mask]).astype(int))
        info['lower_contour_drop']=int(profile.argmax())/d
    return info

def choose(pipe,target,eye,mouth,p,base):
    geo=geometry(target,eye,mouth)
    record=dict(scale=1.,angle=0.,geometry=geo,trials=[])
    if geo is None:return None,record
    _,active=bank_for(pipe,p);h,w=target.shape
    shifts=list(range(base-p['eye_y_search'],base+p['eye_y_search']+1))
    n,lab,stats,_=cv2.connectedComponentsWithStats(np.uint8(eye),8)
    pools=[]
    for i in range(1,n):
        field=lab==i;ref=field&(target>0)
        if ref.sum()<5:continue
        pool,_=candidates(pipe,active,ref,'eye',p)
        if not pool:return None,record
        pools.append((field,pool[:16]))
    winner=None;best=-1e9
    yz,xz=np.where(target>0)
    configs=[(s,a) for s in (1.,.96,1.04) for a in (0.,-2.,2.)]
    pipe._stage('양눈 배율·기울기 비교',len(configs))
    for step,(scale,angle) in enumerate(configs,1):
        if pipe._cancel():raise InterruptedError()
        mat=cv2.getRotationMatrix2D(tuple(geo['center']),angle,scale)
        x=mat[0,0]*xz+mat[0,1]*yz+mat[0,2]
        y=mat[1,0]*xz+mat[1,1]*yz+mat[1,2]
        fits=[]
        raw=target if step==1 else warp_lines(target,mat)
        for field,pool in pools:
            region=cv2.warpAffine(field.astype('uint8'),mat,(w,h),flags=cv2.INTER_NEAREST)>0
            ranked,_=scan(pipe,pool,(raw>0)&region,region,shifts,p)
            fits.append([ranked[s][0]['fit'] if ranked[s] else 0. for s in shifts])
        values=[]
        for j,s in enumerate(shifts):
            lost=float(((x<0)|(x>=w)|(y+s<0)|(y+s>=h)).mean())
            pair=[k[j] for k in fits]
            # Include both eyes, penalize cutting the outline, zoom and rotation.
            value=.6*float(np.mean(pair))+.4*min(pair)-1.4*lost-.002*abs(s-base)
            values.append((value-.21*abs(scale-1)-.003*abs(angle),s,pair,lost))
        score,s,fit,lost=max(values)
        record['trials'].append(dict(scale=scale,angle=angle,score=score,phase=s,eye_fits=fit,lost=lost))
        if step==1:best=score+.008
        elif (score>best and lost<.025 and min(fit)>=p['template_min_fit']
              and all(new+.015>=old for new,old in zip(fit,record['trials'][0]['eye_fits']))):
            best=score;winner=mat;record.update(scale=scale,angle=angle,phase=s)
        pipe._tick(step)
    return winner,record

def warp_lines(binary,mat):
    from sjis_refined_pipeline import thin_image
    h,w=binary.shape
    moved=cv2.warpAffine(binary,mat,(w,h),flags=cv2.INTER_LINEAR)
    return thin_image(np.uint8(moved>=80)*255)

def apply(mat,arrays):
    for a in arrays:
        h,w=a.shape[:2]
        if a.dtype==bool:
            yield cv2.warpAffine(np.uint8(a),mat,(w,h),flags=cv2.INTER_NEAREST)>0
        else:
            yield cv2.warpAffine(a,mat,(w,h),borderValue=(255,255,255) if a.ndim==3 else 0)
