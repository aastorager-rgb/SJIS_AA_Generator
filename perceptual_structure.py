"""A geometric scaffold, optional detail budget, and bounded line simplification.
Not a semantic person/face segmentation model. Manual structural marks override it.
"""
import cv2,numpy as np

def paths(binary):
    pts=set(zip(*np.where(binary>0)))
    def neighbours(p):
        y,x=p;out=[]
        for dy,dx in [(-1,0),(0,1),(1,0),(0,-1),(-1,1),(1,1),(1,-1),(-1,-1)]:
            q=(y+dy,x+dx)
            if q in pts and not(dy and dx and ((y+dy,x) in pts or (y,x+dx) in pts)):out.append(q)
        return out
    adj={p:neighbours(p) for p in pts};visited=set();result=[]
    starts=sorted(pts,key=lambda p:(len(adj[p])==2,p))
    for p in starts:
        if not adj[p]:result.append(np.array([p],np.int32));continue
        for q in adj[p]:
            edge=tuple(sorted((p,q)))
            if edge in visited:continue
            chain=[p];old,cur=p,q;visited.add(edge)
            while True:
                chain.append(cur)
                if len(adj[cur])!=2 or cur==p:break
                nxt=next(v for v in adj[cur] if v!=old);edge=tuple(sorted((cur,nxt)))
                if edge in visited:break
                visited.add(edge);old,cur=cur,nxt
            result.append(np.asarray(chain,np.int32))
    return result

def scaffold(binary,rgb,eye,manual_mesh,manual_detail,rh,p):
    h,w=binary.shape;b=np.uint8(binary>0)*255
    gray=cv2.cvtColor(cv2.resize(rgb,(w,h)),cv2.COLOR_RGB2GRAY)
    smooth=cv2.GaussianBlur(gray,(0,0),max(1.5,rh/8))
    edge=cv2.Canny(smooth,25,65,L2gradient=True)
    coarse=cv2.dilate(edge,np.ones((7,7),np.uint8))>0
    mesh=np.zeros_like(b);detail=np.zeros_like(b);segments=[]
    protect=eye|manual_mesh
    for pts in paths(b):
        yy,xx=pts.T;length=len(pts);span=max(np.ptp(yy),np.ptp(xx));persist=float(coarse[yy,xx].mean())
        forced=protect[yy,xx].any();forced_detail=manual_detail[yy,xx].mean()>.4 and not forced
        major=forced or (not forced_detail and ((span>=rh and length>=rh*1.5 and persist>.3) or span>=rh*3))
        if major:mesh[yy,xx]=255
        else:
            detail[yy,xx]=255
            segments.append((float(length*(.25+persist)),pts))
    # Eye/structural marks protect pixels, not a whole large connected component.
    mesh[protect&(b>0)]=255;detail[mesh>0]=0
    kept=np.zeros_like(b);budget=round(np.count_nonzero(detail)*p['detail_budget']);used=0
    for _,pts in sorted(segments,key=lambda a:-a[0]):
        yy,xx=pts.T;valid=detail[yy,xx]>0;cost=int(valid.sum())
        if cost and used+cost<=budget:
            kept[yy[valid],xx[valid]]=255;used+=cost
    omitted=np.where((detail>0)&(kept==0),255,0).astype(np.uint8)
    target=np.maximum(mesh,np.uint8(kept*p['detail_weight']))
    # Empty/very small sources still retain protected content; never force a
    # detailed texture to survive simply because it fills a large component.
    return target,dict(mesh=mesh,details=detail,retained_details=kept,omitted=omitted),dict(paths=len(segments),detail_pixels=int((detail>0).sum()),retained_detail_pixels=used,mesh_pixels=int((mesh>0).sum()))

def axis_guides(binary,protected,rh,h_levels,p):
    """Snap the TARGET to realizable glyph baselines, never shift rendered text."""
    h,w=binary.shape;out=binary.copy();hm=np.zeros_like(out);vm=hm.copy();records=[]
    vertical=cv2.morphologyEx(np.uint8(binary>0)*255,cv2.MORPH_OPEN,np.ones((7,1),np.uint8))>0
    lines=cv2.HoughLinesP(np.uint8(binary>0)*255,1,np.pi/180,threshold=max(16,rh),minLineLength=max(24,rh*2),maxLineGap=3)
    if lines is None:return out,hm,vm,records
    seen=set()
    for x1,y1,x2,y2 in sorted(lines[:,0].tolist(),key=lambda a:-((a[2]-a[0])**2+(a[3]-a[1])**2)):
        dx,dy=x2-x1,y2-y1
        if abs(dy)<=max(1,abs(dx)*.018) and abs(dx)>=rh*2:
            lo,hi=sorted([x1,x2]);y=round((y1+y2)/2);key=('h',round(y/3),lo//rh,hi//rh)
            if key in seen:continue
            seen.add(key);near=slice(max(0,y-2),min(h,y+3))
            if protected[max(0,y-4):min(h,y+5),lo:hi+1].any():continue
            if (out[near,lo:hi+1]>0).any(0).mean()<.65:continue
            candidates=[r*rh+v for r in range(max(0,y//rh-1),min(h//rh,y//rh+2)) for v in h_levels]
            yy=min(candidates,key=lambda v:abs(v-y)) if candidates else y
            if abs(yy-y)>p['axis_snap']:yy=y
            saved=out[near,lo:hi+1].copy()
            out[near,lo:hi+1]=np.where(vertical[near,lo:hi+1],saved,0);out[yy,lo:hi+1]=255
            hm[max(0,yy-1):min(h,yy+2),lo+3:max(lo+3,hi-2)]=255
            records.append(dict(axis='h',start=[lo,y],end=[hi,y],snapped=yy,shift=yy-y))
        elif abs(dx)<=max(1,abs(dy)*.018) and abs(dy)>=rh*2:
            lo,hi=sorted([y1,y2]);x=round((x1+x2)/2)
            if protected[lo:hi+1,max(0,x-3):min(w,x+4)].any():continue
            vm[lo+3:max(lo+3,hi-2),max(0,x-1):min(w,x+2)]=255
    # Never constrain junctions/corners: both orientations need to remain possible.
    joint=(cv2.dilate(hm,np.ones((5,5),np.uint8))>0)&(cv2.dilate(vm,np.ones((5,5),np.uint8))>0)
    hm[joint]=0;vm[joint]=0
    return out,hm,vm,records
