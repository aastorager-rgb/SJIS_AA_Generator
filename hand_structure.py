"""Conservative broken finger-contour links inside a user-marked hand ROI."""
import cv2,numpy as np

def adjacent(sk,x,y):
    points=[]
    for ny in range(max(0,y-1),min(sk.shape[0],y+2)):
        for nx in range(max(0,x-1),min(sk.shape[1],x+2)):
            if not sk[ny,nx] or (nx==x and ny==y):continue
            # A diagonal sharing an orthogonal ink pixel is a redundant triangle,
            # not a third contour branch. Keep genuine diagonal-only strokes.
            if nx!=x and ny!=y and (sk[y,nx] or sk[ny,x]):continue
            points.append((nx,ny))
    return points

def branch_cost(sk):
    ink=sk>0;branch=np.zeros_like(sk,np.uint8);ys,xs=np.where(ink)
    for x,y in zip(xs,ys):
        if len(adjacent(ink,int(x),int(y)))>2:branch[y,x]=1
    return max(0,cv2.connectedComponents(branch,connectivity=8)[0]-1)+.5*max(0,cv2.connectedComponents(ink.astype(np.uint8),connectivity=8)[0]-3)
def connect(binary,mask,row_height,p,cancel=lambda:False):
    out=binary.copy();bridges=np.zeros_like(binary);records=[]
    if not mask.any() or p['hand_connect_w']<=0:return out,bridges,records
    sk=(binary>0)&mask;yy,xx=np.where(sk);points=[(int(x),int(y)) for x,y in zip(xx,yy) if len(adjacent(sk,int(x),int(y)))==1];endpoints=[]
    for x,y in points:
        path=[(x,y)];old=None;current=(x,y)
        for _ in range(max(4,row_height//2)):
            cx,cy=current;choices=[point for point in adjacent(sk,cx,cy) if point!=old]
            if len(choices)!=1:break
            old,current=current,choices[0];path.append(current)
        if len(path)<4:continue
        vec=np.array(path[0],float)-np.array(path[-1],float);vec/=max(.001,np.linalg.norm(vec));endpoints.append((int(x),int(y),vec))
    pairs=[];limit=p['hand_gap_px']
    for i,(x,y,v) in enumerate(endpoints):
        if cancel():raise InterruptedError()
        for j in range(i+1,len(endpoints)):
            bx,by,bv=endpoints[j];delta=np.array([bx-x,by-y],float);dist=float(np.linalg.norm(delta))
            if not 1.5<dist<=limit:continue
            direction=delta/dist
            # Opposing, facing tangents continue a contour. Sideways links that
            # close the white gap between adjacent fingers are not allowed.
            if np.dot(v,direction)<.72 or np.dot(bv,-direction)<.72:continue
            line=np.zeros_like(binary);cv2.line(line,(x,y),(bx,by),255,1)
            if ((line>0)&~mask).any():continue
            middle=line.copy();cv2.circle(middle,(x,y),2,0,-1);cv2.circle(middle,(bx,by),2,0,-1)
            if ((middle>0)&(binary>0)).any():continue
            pairs.append((dist,i,j,line))
    used=set()
    for dist,i,j,line in sorted(pairs,key=lambda a:a[0]):
        if i in used or j in used:continue
        if ((line>0)&(bridges>0)).any():continue
        used.update([i,j]);bridges=np.maximum(bridges,line)
        records.append(dict(start=list(endpoints[i][:2]),end=list(endpoints[j][:2]),distance_px=dist))
    out=np.maximum(out,bridges);return out,bridges,records
