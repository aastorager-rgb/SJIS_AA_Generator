"""Part-aware line selection in final, shifted display coordinates."""
import cv2
import numpy as np
from perceptual_structure import paths


def expand(a, r):
    return cv2.dilate(a.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))) > 0


def components(mask):
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    for i in range(1,n):
        x,y,w,h,count=map(int,stats[i])
        if count>=12 and min(w,h)>=3:
            yield (x,y,w,h),labels[y:y+h,x:x+w]==i,centers[i]


def detect_pair(rgb,rh):
    """Optional photo fallback. Reject isolated detections and implausible pairs."""
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_eye.xml')
    out=np.zeros(gray.shape,np.uint8)
    if cascade.empty():return out>0
    boxes=cascade.detectMultiScale(gray,1.08,5,minSize=(rh,rh))
    pairs=[]
    for a in boxes:
        for b in boxes:
            w=(a[2]+b[2])/2
            dx=b[0]-a[0];dy=abs(b[1]-a[1])
            if max(a[1],b[1])>.6*gray.shape[0]:continue
            if 1.15*w<dx<3.4*w and dy<.38*dx and abs(a[2]-b[2])<.42*w:
                pairs.append((w-.5*dy-abs(a[2]-b[2])-.17*abs(dx-2*w),a,b))
    if pairs:
        for x,y,w,h in max(pairs,key=lambda t:t[0])[1:]:
            cv2.ellipse(out,(x+w//2,y+h//2),(round(w*.56),round(h*.32)),0,0,360,1,-1)
    return out>0


def follow(scores,step,penalty):
    """Best smooth track, with a limited change of radius/height per sample."""
    n,m=scores.shape
    v=scores[0];back=[]
    k=np.arange(m)
    options=np.arange(-step,step+1)[:,None]
    inds=k+options
    valid=(inds>=0)&(inds<m)
    inds=np.clip(inds,0,m-1)
    for row in scores[1:]:
        a=np.where(valid,v[inds]-penalty*np.abs(options),-1e6)
        prev=inds[a.argmax(0),k];back.append(prev)
        v=row+a.max(0)
    track=[v.argmax()]
    for prev in reversed(back):track.append(prev[track[-1]])
    return np.asarray(track[::-1])


def eye_parts(ink,zone,gray):
    h,w=ink.shape
    y,x=np.indices((h,w))
    blur=cv2.GaussianBlur(gray.astype(np.float32),(0,0),max(.8,w/36))
    dark=np.clip((np.percentile(blur[zone],85)-blur)/max(20,np.ptp(blur[zone])*.7),0,1)
    # Follow the dark upper rim across columns, allowing for tilt.
    near=cv2.GaussianBlur(ink.astype(np.float32),(3,3),.75)
    scores=2.7*near+.74*dark-1.8*np.abs((y+.5)/h-.31)-2*(~zone)
    lid=follow(scores.T,2,.16)
    rim=ink & (abs(y-lid[None,:])<=max(2,h*.09))
    # Estimate iris location from contrast below the lid, with a weak centre prior.
    middle=zone&(y>=lid[None,:])&(y<.87*h)
    mass=(dark+.3*near)*middle*np.exp(-((x/w-.50)/.31)**2)
    cx=int(round((x*mass).sum()/mass.sum())) if mass.sum()>0 else w//2
    radius=min(.245*w,.39*h)
    cy=min(int(.64*h),int(lid[cx]+radius*.58))
    dist=np.hypot(x-cx,y-cy)
    core=ink&middle&(dist<=radius*1.38)
    opened=np.count_nonzero(core&(y>lid[cx]+.20*h))>=max(3,w//15)
    # No invented circle on closed or covered eyes. Prefer the visible arc.
    iris=core&((dist>.48*radius)|(dark>.48)) if opened else np.zeros_like(rim)
    corner=ink&((x<.18*w)|(x>.82*w))&(abs(y-lid[None,:])<h*.19)
    return rim|corner,iris,(cx,cy) if opened else None


def jaw_band(ref,gray,eyes,mouths,avoid,rh):
    """Trace a smooth cheek/chin band in eye coordinates, clipped to observed ink."""
    jaw=np.zeros_like(ref);mid=None
    if not 1<=len(eyes)<=2 or len(mouths)>1:return jaw,mid
    m=mouths[0] if mouths else None
    if len(eyes)==1:
        e=eyes[0]
        if m is None or not .43<abs(e[0]-m[0])/max(1,m[1]-e[1])<1.35:return jaw,mid
        eyes=[e,np.array([2*m[0]-e[0],e[1]])]
    a,b=sorted(eyes,key=lambda pt:pt[0])
    origin=(a+b)/2;d=float(np.linalg.norm(b-a))
    if d<rh*1.5 or b[0]-a[0]<d*.80:return jaw,mid
    u=(b-a)/d;v=np.array([-u[1],u[0]])
    depth=1.68*d;offset=0
    if m is not None:
        if not .35*d<(m-origin)@v<1.85*d or abs((m-origin)@u)>.52*d:return jaw,mid
        face_height=(m-origin)@v
        depth=face_height+min(.72*d,.61*face_height)
        offset=(m-origin)@u
    h,w=ref.shape
    ang=np.linspace(.085,np.pi-.085,max(48,round(4*d)))[:,None]
    span=max(8,int(.46*d))
    scale=1+np.arange(-span,span+1)/d
    radius=d*np.clip(.46+.46*depth/d,.77,1.18)
    curve=(np.cos(ang)*radius+offset*np.sin(ang)**2)*scale
    below=depth*np.sin(ang)*scale
    x=np.rint(origin[0]+curve*u[0]+below*v[0]).astype(int)
    y=np.rint(origin[1]+curve*u[1]+below*v[1]).astype(int)
    valid=(x>=0)&(x<w)&(y>=0)&(y<h)
    x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
    possible=ref&~avoid
    on=cv2.distanceTransform(np.uint8(~possible),cv2.DIST_L2,3)[y,x]
    coarse=expand(cv2.Canny(cv2.GaussianBlur(gray,(7,7),1.6),25,65)>0,3)
    # Compare the inner side to a local cheek sample. Hair and collars are
    # common false positives when they run parallel to the face border.
    smooth=cv2.GaussianBlur(gray.astype(np.float32),(0,0),max(1.,d*.025))
    def sample(t):
        sx=np.clip(np.rint(origin[0]+(x-origin[0])*t).astype(int),0,w-1)
        sy=np.clip(np.rint(origin[1]+(y-origin[1])*t).astype(int),0,h-1)
        return smooth[sy,sx]
    inner=sample(.91);outer=sample(1.09)
    face=sample(.67)
    contrast=np.minimum(1,abs(inner-outer)/65)
    foreign=np.clip((abs(inner-face)-52)/95,0,1)
    evidence=np.maximum(0,1-on/3)*(1+.34*coarse[y,x]+.7*contrast-.86*foreign)
    score=evidence-2.05*abs(scale-1)-1.25*(~valid|avoid[y,x])
    k=follow(score,2,.17)
    j=np.arange(len(k));xx=x[j,k];yy=y[j,k]
    hit=(on[j,k]<=2.2)&valid[j,k]&(foreign[j,k]<.9)
    if hit.mean()<.20:return jaw,mid
    jaw[yy[hit],xx[hit]]=True
    jaw=expand(jaw,max(2,rh//6))&possible
    n,cl,stats,_=cv2.connectedComponentsWithStats(jaw.astype(np.uint8),8)
    jaw&=stats[cl,4]>=max(5,rh//2)
    mid=int(round(origin[0]+offset+depth*v[0]))
    return jaw,mid


def fingers(ink,rh):
    """Long borders, parallel dividers, and short curves joining two dividers."""
    border=np.zeros_like(ink);tips=border.copy();seam=border.copy()
    for pts in paths(ink):
        y,x=pts.T
        if len(pts)>=.76*rh and max(np.ptp(x),np.ptp(y))>=.50*rh:
            border[y,x]=True
    # Scan in both directions so tilted and horizontal hands are supported.
    for lines,dividers in [(ink,seam),(ink.T,seam.T)]:
        tracks=np.zeros_like(lines)
        for row,source in enumerate(lines):
            i=np.flatnonzero(source)
            gaps=np.diff(i)
            k=np.flatnonzero((gaps>=max(3,.23*rh))&(gaps<=1.45*rh))
            tracks[row,i[k]]=tracks[row,i[k+1]]=True
        support=cv2.boxFilter(tracks.astype(np.float32),-1,(7,9),normalize=False)
        dividers|=tracks&(support>=5)
    close=expand(border|seam,max(2,rh//4))
    for pts in paths(ink):
        if len(pts)<4:continue
        y,x=pts.T
        if not (close[y[0],x[0]] and close[y[-1],x[-1]]):continue
        # A rounded tip has tangents which turn back toward the palm.
        for i in range(3,len(pts)-3):
            j=min(i,len(pts)-1-i,max(4,int(rh*.46)))
            a,b=pts[i-j]-pts[i],pts[i+j]-pts[i]
            if a@b>-.42*np.linalg.norm(a)*np.linalg.norm(b):
                tips[y[i-2:i+3],x[i-2:i+3]]=True
        if len(pts)<rh and np.linalg.norm(pts[0]-pts[-1])>=rh*.28:
            tips[y,x]=True
    return border,seam,tips


def analyse(target,rgb,eyes,mouth,hand,jaw_hint,mesh,detail,rh,p):
    ref=target>0;gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    labels=np.zeros(ref.shape,np.uint8)
    role=np.zeros_like(labels)
    # Roles: 1 lash, 2 iris, 3/4 cheeks, 5 chin, 6 edge, 7 divider, 8 fingertip.
    info=dict(eyes=[],hands=[],auto=False)
    if p['part_auto'] and not eyes.any() and (p['part_eye_w'] or p['part_jaw_w']):
        eyes=detect_pair(rgb,rh)&~(mouth|hand|detail)
        info['auto']=bool(eyes.any())
    centres=[]
    for (x,y,w,h),zone,c in components(eyes):
        centres.append(c)
        if not p['part_eye_w']:continue
        sl=np.s_[y:y+h,x:x+w];ink=ref[sl]&zone
        if ink.sum()<4:continue
        lid,iris,pt=eye_parts(ink,zone,gray[sl])
        labels[sl][zone]=1
        role[sl][iris]=2;role[sl][lid]=1
        info['eyes'].append(dict(box=[x,y,w,h],centre=None if pt is None else [x+pt[0],y+pt[1]]))
    if p['part_jaw_w']:
        avoid=expand(eyes|mouth|hand|detail,2)
        if jaw_hint.any():
            jaw=ref&jaw_hint;mid=int(np.median(np.where(jaw_hint)[1]))
        else:
            jaw,mid=jaw_band(ref,gray,centres,[c for _,_,c in components(mouth)],avoid,rh)
        if jaw.any():
            xx=np.nonzero(jaw)[1]
            labels[expand(jaw,max(4,rh//2))&~avoid]=2
            role[jaw]=np.where(abs(xx-mid)<np.ptp(xx)*.16,5,np.where(xx<mid,3,4))
    if p['part_hand_w']:
        for (x,y,w,h),zone,_ in components(hand):
            sl=np.s_[y:y+h,x:x+w];ink=ref[sl]&zone
            edge,seam,tip=fingers(ink,rh)
            if not (edge|seam|tip).any():continue
            role[sl][edge]=6;role[sl][seam]=7;role[sl][tip]=8
            labels[sl][zone]=3
            info['hands'].append(dict(box=[x,y,w,h],divider_px=int(seam.sum()),tip_px=int(tip.sum())))
    labels[detail|mouth]=0
    role[labels==0]=0
    primary=(role>0)|(mesh&ref&(labels>0))
    secondary=(labels>0)&ref&~primary
    layers=dict(part_main=primary,part_detail=secondary,part_eye=primary&(labels==1),
                part_jaw=primary&(labels==2),part_hand=primary&(labels==3),
                part_iris=role==2,part_seam=role==7,part_tip=role==8)
    info.update(primary=int(primary.sum()),secondary=int(secondary.sum()))
    return labels,role,layers,info
