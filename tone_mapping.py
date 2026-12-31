"""Light AA tone measured in actual rendered alpha, independent of line costs."""
import numpy as np
# Audited periodic areas in 4,428 distinct latest Huku AA bodies. Spaces are
# part of the period, not arbitrary position correction. Keep each pair atomic.
PAIRS=['.　','. ',':　',': ','.:',':;', '; ',"';",'.;',',;','i:',';i','i!','i|','il','l|',':l',':ｉ']
POINTS=['　',' ','.',':',';']+PAIRS
HATCH=['/','ニ','ﾆ','二','三']
PALETTE=POINTS+HATCH
def map_tone(tone,p):
    adjusted=np.clip((np.asarray(tone)-.5)*p['contrast']+.5-p['brightness'],0,1)
    return np.float32(p['tone_ceiling']*p['tone_weight']*adjusted**p['tone_gamma'])
def allowed(g,p):
    palette=PALETTE if p.get('tone_pattern')=='선 해칭 포함' else POINTS
    return g['char'] in palette and g['coverage'].mean()<=p['tone_ceiling']+.0001
def cost(g,target,p):
    density=float(g['coverage'].mean());width=g['width']
    # The old 2~4 point line penalties dominated all pale tone candidates.
    prior=.001*p['dot_penalty']*g['char'].count('.')+.002*p['custom_penalty']*sum(c in p['custom_chars'] for c in g['char'])
    return 40*width*(target-density)**2+.003*bool(g['char'].strip())+prior


def region_plan(pipe,tone,protected,p):
    """Connected similar-value cells share one measured period and horizontal phase."""
    import cv2
    rh=pipe.row_height;h,w=tone.shape
    coarse=tone.reshape(-1,rh,w).mean(1)
    barrier=protected.reshape(-1,rh,w).any(1)
    level=max(.0001,p['tone_weight']*p['tone_ceiling'])
    buckets=np.rint(cv2.GaussianBlur(coarse,(9,1),2)*6/level).astype(int)
    buckets[barrier]=-1
    candidates=[i for i,g in enumerate(pipe.glyphs) if allowed(g,p) and
                (g['char'] in PAIRS+HATCH or g['char']=='　')]
    plan=np.full_like(buckets,-1);phase=plan.copy();values=coarse.copy();count=0
    for value in np.unique(buckets):
        if value<0:continue
        n,lab,stats,_=cv2.connectedComponentsWithStats(np.uint8(buckets==value),connectivity=4)
        for k in range(1,n):
            x,y,width,height,area=map(int,stats[k])
            if width<12:continue
            rr,cc=np.where(lab[y:y+height,x:x+width]==k)
            region=(rr+y,cc+x)
            local=float(np.median(coarse[region]))
            if not candidates:continue
            pick=min(candidates,key=lambda i:cost(pipe.glyphs[i],local,p)/pipe.glyphs[i]['width'])
            plan[region]=pick;phase[region]=x;values[region]=local;count+=1
    return plan,phase,values,count

def period_cost(pipe,plan,row,x,i,p):
    choice,phase,values,_=plan
    g=pipe.glyphs[i];width=g['width'];mid=x+width//2
    preferred=choice[row,mid]
    if preferred<0:return 0.
    pattern=pipe.glyphs[preferred];unit=pattern['width']
    if g['char'].isspace() and pattern['char'].isspace():return 0.
    if i!=preferred:return width*(.006 if g['char'].isspace() else .03)
    return .0 if (x-phase[row,mid])%unit==0 else .032
