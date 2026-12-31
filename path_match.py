"""Cross-row path planning with a measured, smoothed HukuTemp prior."""
from pathlib import Path
from collections import defaultdict
from functools import lru_cache
from math import log1p
import json
import cv2
import numpy as np
from palette_roles import PURE_H
from perceptual_structure import paths

@lru_cache(maxsize=1)
def style():
    data=json.loads((Path(__file__).parent/'models/path_style.json').read_text('utf8'))
    return {key:{tuple(t[:-1]):log1p(t[-1]) for t in data[key]}
            for key in ('pairs','steps','junctions','forks')}

def trace(binary,guard,rh):
    """Join opposite tangents at intersections. Keep branches as possible forks."""
    curves=paths(binary)
    nodes=defaultdict(list)
    for i,a in enumerate(curves):
        if len(a)<4:continue
        for end,arr in enumerate((a,a[::-1])):
            v=arr[min(len(a)-1,8)]-arr[0]
            nodes[tuple(arr[0])].append((i,end,v/max(1,np.linalg.norm(v))))
    mate={};joints=[]
    for (y,x),arms in nodes.items():
        if len(arms)<2:continue
        if not guard[y,x]:
            joints.append((int(y),int(x),'branch'))
        for cost,i,a,j,b in sorted((float(v@u),i,a,j,b) for i,a,v in arms for j,b,u in arms if i<j):
            if cost>-.86:break
            if (i,a) not in mate and (j,b) not in mate:mate[i,a]=(j,b);mate[j,b]=(i,a)
    chains=[];seen=set()
    for i,pts in enumerate(curves):
        if len(pts)<4 or i in seen:continue
        seen.add(i);chain=pts
        for e in (1,0):
            key=(i,e)
            while key in mate:
                j,b=mate[key]
                if j in seen:break
                seen.add(j)
                tail=curves[j] if b==0 else curves[j][::-1]
                chain=np.vstack((chain,tail[1:])) if e else np.vstack((tail[:0:-1],chain))
                key=(j,1-b)
        if len(chain)>=rh*.65:chains.append(chain)
    tracks=[];tips=set()
    for curve in chains:
        y,x=curve.T
        for k in range(6,len(curve)-6,3):
            dy1,dx1=curve[k-6]-curve[k];dy2,dx2=curve[k+6]-curve[k]
            if dx1*dx2<0 and dy1*dy2>=6 and not guard[y[k],x[k]]:
                cell=(y[k]//5,x[k]//5)
                if cell not in tips:
                    tips.add(cell);joints.append((int(y[k]),int(x[k]),'A' if dy1>0 else 'V'))
        if np.ptp(y)<rh:continue
        # Split at turns so a U-shaped contour produces two independent legs.
        simple=cv2.approxPolyDP(curve[:,::-1].copy(),2.0,False).reshape(-1,2)
        start=0;cuts=[0];prev=0
        for point in simple[1:]:
            idx=start+int(np.argmin((x[start:]-point[0])**2+(y[start:]-point[1])**2))
            dy=y[idx]-y[start]
            if dy*prev<0:cuts.append(start)
            if dy:prev=dy
            start=idx
        cuts.append(len(y)-1)
        for a,b in zip(cuts,cuts[1:]):
            piece=curve[a:b+1]
            if len(piece)<rh:continue
            rows=piece[:,0]//rh;track=[]
            for r in range(int(rows.min()),int(rows.max())+1):
                q=piece[rows==r];yy,xx=q.T
                if not len(q) or np.ptp(yy)<rh*.5 or guard[yy,xx].any() or np.ptp(xx)>rh*1.45:
                    if len(track)>1:tracks.append(track)
                    track=[];continue
                m,c=np.polyfit(yy-r*rh,xx,1)
                if abs(m)>1.45 or np.mean(abs(xx-m*(yy-r*rh)-c))>2.2:
                    if len(track)>1:tracks.append(track)
                    track=[];continue
                track.append((r,float(c+m*rh/2),float(m*rh),q))
            if len(track)>1:tracks.append(track)
    return tracks,joints

def line_glyphs(pipe):
    out=[]
    for i,g in enumerate(pipe.glyphs):
        if len(g['char'])!=1 or not g['char'].strip():continue
        y,x=np.where(g['mask'])
        if len(x)<7 or np.ptp(y)<pipe.row_height*.51 or len(x)>pipe.row_height*1.5:continue
        slope=g['slope'];intercept=float(x.mean()-slope*y.mean())
        if np.mean(np.abs(x-(slope*y+intercept)))>1.4:continue
        out.append((i,g['char'],intercept+slope*pipe.row_height/2,slope*pipe.row_height,
                    float(np.ptp(y))/pipe.row_height,g['width']))
    return out

def proposals(pipe,part,scores,glyphs,guard,p):
    r,center,step,q=part;rh=pipe.row_height;w=len(scores)
    limit=p['x_tolerance'];pool=[]
    for i,c,mid,delta,height,width in glyphs:
        if abs(step-delta)>rh*.52:continue
        pos=int(round(center-mid))
        for x in range(max(0,pos-limit),min(pos+limit,w-width)+1):
            if guard[:,x:x+width].any():continue
            z=x+mid;offset=z-center
            if abs(offset)>limit+.51:continue
            err=abs(step-delta)*.22+abs(offset)*.9
            old=float(scores[x,i])
            # Keep actual image evidence. Long strokes can survive a small local deficit.
            if old< -8:continue
            utility=.34*old+3*height-err
            pool.append((utility,i,x,c,z,delta))
    return sorted(pool,reverse=True)[:9]

def best_chain(seq,parts,rh,model):
    """Second order DP over measured centre positions. Follow curvature changes."""
    states={(None,k):(item[0],[k]) for k,item in enumerate(seq[0])}
    unit=18/rh
    for r in range(1,len(seq)):
        updated={}
        source_step=parts[r][1]-parts[r-1][1]
        for (j,k),(score,route) in states.items():
            a=seq[r-1][k]
            for n,b in enumerate(seq[r]):
                dx=b[4]-a[4];d=round(dx*unit)
                gap=abs(dx-(a[5]+b[5])*.5)
                trans=.32*model['pairs'].get((a[3],b[3],d),0)-.64*gap-.5*abs(dx-source_step)
                if j is not None:
                    prev=seq[r-2][j];last=a[4]-prev[4]
                    curv=source_step-parts[r-1][1]+parts[r-2][1]
                    trans+=.23*model['steps'].get((prev[3],a[3],b[3],round(last*unit),d),0)
                    trans-=.55*abs(dx-last-curv)
                value=score+b[0]+trans
                if (k,n) not in updated or value>updated[k,n][0]:
                    updated[k,n]=(value,route+[n])
        states=updated
    _,route=max(states.values())
    return [row[k] for row,k in zip(seq,route)]

def guide_paths(pipe,tracks,scores,guard,bonuses,view,p,model):
    rh=pipe.row_height;glyphs=line_glyphs(pipe);count=0
    for track in tracks:
        if pipe._cancel():raise InterruptedError()
        seq=[];parts=[]
        for part in track+[None]:
            row=[]
            if part:
                r=part[0];row=proposals(pipe,part,scores[r],glyphs,guard[r*rh:(r+1)*rh],p)
            if not row:
                if len(seq)>=2:
                    count+=1
                    for part1,candidate in zip(parts,best_chain(seq,parts,rh,model)):
                        r,_,_,q=part1;_,i,x,c,mid,dx=candidate
                        key=(x,i)
                        value=p['path_weight']*(6+min(4,len(parts)))
                        bonuses[r][key]=max(bonuses[r][key],value)
                        view[tuple(q.T)]=255
                seq=[];parts=[]
            else:
                seq.append(row);parts.append(part)
    return count


def guide_joints(pipe,nodes,binary,guard,scores,pl,bonuses,view,p,model):
    bychar={g['char']:i for i,g in enumerate(pipe.glyphs)}
    rh=pipe.row_height;h,w=binary.shape
    base=defaultdict(list)
    for (kind,token),prior in model['junctions'].items():
        if len(base[kind])>=30 or not all(c in bychar for c in token):continue
        ids=[bychar[c] for c in token]
        mask=np.hstack([pipe.glyphs[i]['mask'] for i in ids])
        yy,xx=np.where(mask)
        if len(xx)<7:continue
        base[kind].append((token,ids,prior,yy,xx,mask.shape[1]))
    dist=cv2.distanceTransform(np.uint8(binary==0),cv2.DIST_L2,3)
    used=set();count=0
    for y,x,kind in nodes:
        r=y//rh;u=y%rh
        if (r,x//6) in used:continue
        if kind=='A' and u>rh*.62 or kind=='V' and u<rh*.33:continue
        used.add((r,x//6))
        arms=('A','V','branch') if kind=='branch' else (kind,)
        choices=[]
        for arm in arms:
            for token,ids,prior,ys,xs,width in base[arm]:
                if len(ids)==1 and len(ys)>rh*1.8:continue
                # Distinct tangent directions must have ink near the same node.
                at=np.abs(ys-u)<=3
                if not at.any():continue
                x0=round(x-xs[at].mean())
                for left in range(max(0,x0-1),min(w-width,x0+1)+1):
                    if guard[r*rh:(r+1)*rh,left:left+width].any():continue
                    fit=float(np.maximum(0,1-dist[r*rh+ys,left+xs]/2.4).mean())
                    if fit<.58:continue
                    pos=left;keys=[];score=0
                    for i in ids:
                        score+=float(scores[r][pos,i]);keys.append((pos,i));pos+=pipe.glyphs[i]['width']
                    if score< -3:continue
                    fork=0
                    if len(ids)==2:
                        other=r+(1 if arm=='V' else -1)
                        if 0<=other<len(pl):
                            for idx,ox in pl[other]:
                                g=pipe.glyphs[idx]
                                if abs(ox+g['width']/2-x)<7:
                                    fork=max(fork,model['forks'].get(('up' if arm=='V' else 'down',token,g['char']),0))
                    choices.append((fit*5+score*.12+prior*.22+.22*fork,keys,fit))
        if choices:
            _,keys,fit=max(choices)
            for key in keys:bonuses[r][key]=max(bonuses[r][key],p['junction_weight']*fit*6/len(keys))
            cv2.circle(view,(x,y),3,160,1);count+=1
    return count

def horizontal(pipe,binary,guard,bonus,p):
    # A long run can fall just outside a detected Hough segment.
    if not p['straight_w'] or not p['mesh_enabled']:return
    rh=pipe.row_height
    hm=cv2.morphologyEx(np.uint8((binary>0)&~guard),cv2.MORPH_OPEN,np.ones((1,rh+6),np.uint8))
    for r in range(len(bonus)):
        run=hm[r*rh:(r+1)*rh]
        if not run.any():continue
        for i,g in enumerate(pipe.glyphs):
            if g['char'] not in PURE_H or g['stroke_ratio']>1.4:continue
            y=int(np.argmax(g['mask'].sum(1)));tol=p['y_tolerance'];cw=g['width']
            if cw>run.shape[1]:continue
            mass=np.convolve(run[max(0,y-tol):y+tol+1].max(0),np.ones(cw),'valid')
            for x in np.flatnonzero(mass>=cw*.86):
                bonus[r][int(x),i]=max(bonus[r][int(x),i],min(1.,p['straight_w']/3)*p['path_weight']*cw*.8)

def review_intervals(pipe,old,new,stripe,guard,bonus,review):
    """Splice only between common output cursor positions, preserving the suffix."""
    g=pipe.glyphs;w=stripe.shape[1]
    old_pos={x:k for k,(_,x) in enumerate(old)}
    new_pos={x:k for k,(_,x) in enumerate(new)}
    edges=sorted(set(old_pos)&set(new_pos)|{0,w})
    out=[];accepted=declined=0
    near=cv2.distanceTransform(np.uint8(stripe==0),cv2.DIST_L2,3)
    for x,end in zip(edges,edges[1:]):
        a=old[old_pos.get(x,len(old)):old_pos.get(end,len(old))]
        b=new[new_pos.get(x,len(new)):new_pos.get(end,len(new))]
        if a==b:out.extend(a);continue
        def grade(tokens):
            canvas=np.zeros_like(stripe[:,x:end]);reward=0
            for i,ox in tokens:
                item=g[i];u=ox-x;v=u+item['width']
                canvas[:,u:v]=item['mask']>0
                reward+=bonus.get((ox,i),0.)
            ref=stripe[:,x:end]>0
            hit=cv2.dilate(canvas,np.ones((3,3),np.uint8)).astype(bool)&ref
            extra=(canvas>0)&(near[:,x:end]>2.4)
            return hit.sum(),extra.sum(),reward,canvas
        ha,ea,ra,ca=grade(a);hb,eb,rb,cb=grade(b)
        better=hb-ha-(eb-ea)*1.6+min(3.,(rb-ra)*.35)>=0 and hb>=ha-2 and eb<=ea
        ok=(not review or better) and not ((ca!=cb)&guard[:,x:end]).any()
        if ok:accepted+=1;out.extend(b)
        else:declined+=1;out.extend(a)
    # A half-space boundary can be legal in both inputs but illegal in a splice.
    text=''.join(g[i]['char'] for i,_ in out)
    if text.startswith(' ') or '  ' in text:return old,0,declined+accepted
    return out,accepted,declined

def flatten(pipe,row,stripe,guard,p):
    """Replace runs of hooked glyphs without moving a single suffix character."""
    g=pipe.glyphs
    if not (p['mesh_enabled'] and p['straight_w'] and p['path_weight'] and p['y_tolerance']):return row,0
    levels=[(int(a['mask'].sum(1).argmax()),i) for i,a in enumerate(g) if a['char'] in '─￣＿' and len(a['char'])==1]
    j=0;count=0;row=row.copy()
    while j<len(row):
        start=j
        while j<len(row) and g[row[j][0]]['char'] in ('冖','￢'):j+=1
        if j==start:j+=1;continue
        if j-start<3:continue
        left=row[start][1];right=row[j-1][1]+g[row[j-1][0]]['width']
        if guard[:,left:right].any():continue
        target=(stripe[:,left:right]>0).sum(1)
        y=int(target.argmax())
        if target[y]<.72*(right-left) or target.sum()>1.35*(right-left):continue
        options=[(abs(v-y),i) for v,i in levels if all(g[t]['width']==g[i]['width'] for t,x in row[start:j])]
        if options:
            err,i=min(options)
            if err<=p['y_tolerance']+p['hook_extra']:
                row[start:j]=[(i,x) for t,x in row[start:j]];count+=j-start
    return row,count

def improve(pipe,binary,protect,roi,scores,pl,p):
    view=np.zeros_like(binary)
    if not (p['path_weight'] or p['junction_weight']):return pl,{},view
    pipe._stage('경로와 접합부 분석')
    model=style();rh=pipe.row_height
    guard=cv2.dilate(np.uint8(protect),np.ones((3,3),np.uint8)).astype(bool)
    for r,items in pipe._anchor_rows.items():
        for i,x in items:guard[r*rh:(r+1)*rh,x:x+pipe.glyphs[i]['width']]=True
    tracks,nodes=trace(binary,guard,rh)
    bonus=[defaultdict(float) for _ in scores]
    nt=nj=0
    if p['path_weight']:
        nt=guide_paths(pipe,tracks,scores,guard,bonus,view,p,model)
        horizontal(pipe,binary,guard,bonus,p)
    if p['junction_weight']:
        nj=guide_joints(pipe,nodes,binary,guard,scores,pl,bonus,view,p,model)
    rows=[r for r,b in enumerate(bonus) if b]
    report=dict(tracks=nt,junctions=nj,accepted=0,rejected=0,reviewed_rows=len(rows),straightened=0,
                row_changes={},hook_rows={})
    if rows:pipe._stage('경로별 부분 재매칭',len(rows))
    for k,r in enumerate(rows):
        if pipe._cancel():raise InterruptedError()
        span=slice(r*rh,(r+1)*rh)
        updated=scores[r].copy()
        # Empty intervals are for spaces and the existing quiet-gap correction.
        mass=np.r_[0,np.cumsum((binary[span]>0).any(0))]
        for width,ids in pipe.groups.items():
            free=np.where(mass[width:]==mass[:-width])[0]
            noisy=[i for i in ids if pipe.glyphs[i]['char'].strip() and pipe.glyphs[i]['char']!='.']
            if noisy and len(free) and not p['bg_mode'].startswith('1'):
                updated[np.ix_(free,noisy)]=-1e8
        for i,x in pl[r]:updated[x,i]+=.25
        for key,reward in bonus[r].items():updated[key]+=reward
        pipe._active_row=r
        _,new=pipe._place(updated,binary[span],roi[span],p)
        pl[r],good,bad=review_intervals(pipe,pl[r],new,binary[span],guard[span],bonus[r],p['path_review'])
        report['accepted']+=good;report['rejected']+=bad
        if good:report['row_changes'][r]=good
        pipe._tick(k+1)
    for r,row in enumerate(pl):
        span=slice(r*rh,(r+1)*rh)
        pl[r],count=flatten(pipe,row,binary[span],guard[span],p)
        report['straightened']+=count
        if count:report['hook_rows'][r]=count
    return pl,report,view


def audit(pipe,binary,reference,candidate,report,mask):
    """Compare realized text after spacing; keep whole rows if splicing risks spacing."""
    from sjis_refined_pipeline import render_text
    from feature_templates import skeleton
    from feature_metrics import distances
    h,w=binary.shape;rh=pipe.row_height
    def dist(rows):
        text='\n'.join(''.join(pipe.glyphs[i]['char'] for i,x in row) for row in rows)
        return distances(skeleton(255-render_text(text,pipe.font,h,w,rh)[:,:,0]))
    old=dist(reference);new=dist(candidate)
    branches=defaultdict(int);long=np.zeros_like(binary,bool)
    for pts in paths(binary):
        if len(pts)>=6:
            branches[tuple(pts[0])]+=1;branches[tuple(pts[-1])]+=1
        if len(pts)>=rh*2:long[tuple(pts.T)]=True
    joints=np.zeros_like(binary,bool)
    for pt,count in branches.items():
        if count>=3:joints[pt]=True
    lost=(old<=2.4)&(new>2.4)
    recovered=(old>2.4)&(new<=2.4)
    declined=[]
    for r,(before,after) in enumerate(zip(reference,candidate)):
        if before==after:continue
        y=slice(r*rh,(r+1)*rh)
        missing=int((lost[y]&long[y]).sum());gain=int((recovered[y]&long[y]).sum())
        # A deliberate same-width straight replacement is evaluated within its own Y budget.
        replaced=r in report['hook_rows']
        if (lost[y]&joints[y]).any() or (missing>gain+3 and not replaced) or (lost[y]&mask[y]&(binary[y]>0)).any():
            candidate[r]=before;declined.append(r)
            report['accepted']-=report['row_changes'].pop(r,0)
            report['straightened']-=report['hook_rows'].pop(r,0)
    report['restored_rows']=declined
    final=dist(candidate) if declined else new
    report['target_junctions']=int(joints.sum())
    report['missed_junctions']=int((joints&(final>2.4)).sum())
    report['long_path_coverage']=float((final[long]<=2.4).mean()) if long.any() else None
    return set(declined)
