"""Geometry diagnostics. Pupil proxies are not semantic landmark detections."""
import cv2
import numpy as np
from feature_templates import f1

def topology(a):
    b=np.pad(np.uint8(a>0),1)
    n,_,_,_=cv2.connectedComponentsWithStats(b,connectivity=8)
    nb,labels,_,_=cv2.connectedComponentsWithStats(1-b,connectivity=4)
    outside=int(labels[0,0]);holes=sum(i!=outside for i in range(1,nb))
    return dict(components=n-1,holes=holes)

def descriptor(a):
    yy,xx=np.where(a)
    if not len(xx):return dict(width=0,height=0,lower_x=.5,lower_y=.5,angle=0.,openness=0.)
    x0,x1,y0,y1=xx.min(),xx.max(),yy.min(),yy.max();w=max(1,x1-x0+1);h=max(1,y1-y0+1)
    lower=yy>=y0+.4*h;upper=yy<=y0+.35*h
    ux=xx[upper].astype(float);uy=yy[upper].astype(float)
    slope=float(np.dot(ux-ux.mean(),uy-uy.mean())/max(1,np.sum((ux-ux.mean())**2))) if len(ux)>2 else 0.
    return dict(width=int(w),height=int(h),lower_x=float((xx[lower].mean()-x0)/w) if lower.any() else .5,
                lower_y=float((yy[lower].mean()-y0)/h) if lower.any() else .5,
                angle=float(np.arctan(slope)),openness=float(h/w))

def distances(a):
    return cv2.distanceTransform(np.uint8(~a),cv2.DIST_L2,3) if a.any() else np.full(a.shape,99,np.float32)

def direction(a):
    yy,xx=np.indices(a.shape,dtype=np.float32);b=a.astype(np.float32)
    def blur(v):return cv2.GaussianBlur(v,(0,0),2)
    m=blur(b)+1e-6;mx=blur(b*xx)/m;my=blur(b*yy)/m
    xx2=blur(b*xx*xx)/m-mx*mx;yy2=blur(b*yy*yy)/m-my*my;xy=blur(b*xx*yy)/m-mx*my
    angle=.5*np.arctan2(2*xy,xx2-yy2)
    return angle

def measure(a,b):
    a=np.asarray(a,bool);b=np.asarray(b,bool)
    da,db=distances(a),distances(b);na,nb=int(a.sum()),int(b.sum())
    chamfer=float((db[a].mean()+da[b].mean())*.5) if na and nb else 99.
    aa,bb=descriptor(a),descriptor(b);ta,tb=topology(a),topology(b)
    orient=float(np.mean((1+np.cos(2*(direction(a)[a&b]-direction(b)[a&b])))*.5)) if (a&b).any() else 0.
    proxy=float(np.hypot(aa['lower_x']-bb['lower_x'],aa['lower_y']-bb['lower_y'])) if na and nb else 1.
    return dict(f1=float(f1(a,b)),chamfer_px=chamfer,orientation_agreement=orient,
                lower_ink_anchor_error=proxy,ink_ratio=float(na/max(1,nb)),
                component_error=abs(ta['components']-tb['components']),hole_error=abs(ta['holes']-tb['holes']),
                rendered_topology=ta,target_topology=tb)

def objective(metrics):
    return .72*metrics['f1']+.12*np.exp(-metrics['chamfer_px']/3)+.08*metrics['orientation_agreement']+.08*max(0,1-metrics['lower_ink_anchor_error'])
