"""Use a common upper/lower combination when the complete template did not fit."""
import json
from pathlib import Path
import numpy as np


def patterns(p,model,h,rh):
    photo=(p['eye_style']=='실재 인물형' or
           p['eye_style']=='혼합' and 'Photo' in p['line_method'])
    if h>=rh*1.7 and not photo and p['template_sources']!='강좌·팔레트':
        for a,b,n in model['pairs']:
            yield [a,b],n
    elif photo:
        for t in json.loads(Path(p['template_path']).read_text('utf8'))['templates']:
            if t['kind']!='eye' or t.get('style')!='realistic':continue
            if p['template_sources']!='HukuTemp + 강좌·팔레트' and (p['template_sources']=='HukuTemp')!=(t.get('origin','huku')=='huku'):continue
            if len(t['rows'])==(1 if h<rh*1.65 else 2) and [q['row'] for q in t['rows']]==list(range(len(t['rows']))):
                yield [q['text'] for q in t['rows']],1


def choose(pipe,box,centre,roles,ref,windows,model,p):
    """Match rows jointly around the iris, leaving room for the corners and glasses."""
    from part_match import solve,distance
    gs=pipe.glyphs;rh=pipe.row_height
    x,y,w,h=box;cx,cy=centre
    if p['eye_style']=='그림형' and h<rh*1.7:return None
    candidates=list(patterns(p,model,h,rh))
    if not candidates:return None
    photo=p['eye_style']=='실재 인물형' or p['eye_style']=='혼합' and 'Photo' in p['line_method']
    if photo and h>=rh*1.65:
        candidates.extend(patterns(p,model,rh,rh))
    count=max(len(pair) for pair,n in candidates)
    row0=cy//rh if photo or count==1 else round((cy-.94*rh)/rh)
    selected=[]
    for r in range(row0,row0+count):
        window=next((item for item in windows if item['r']==r and item['l']<cx<item['end']),None)
        if not window:
            if selected and photo:break
            return None
        selected.append(window)
    count=len(selected)
    by_char={g['char']:i for i,g in enumerate(gs) if len(g['char'])==1}
    left=min(a['l'] for a in selected);right=max(a['end'] for a in selected)
    sl=np.s_[row0*rh:(row0+count)*rh,left:right]
    target=ref[sl];zone=roles[sl]
    yy,xx=np.indices(target.shape)
    eye=(xx+left>=x)&(xx+left<x+w)&(yy+row0*rh>=y)&(yy+row0*rh<y+h)
    key=((zone==1)|(zone==2))&eye
    if (zone==2).sum()<3 or key.sum()<8:return None
    dt=distance(target)
    def rate(proposal):
        pixels=np.zeros_like(key)
        for j,pl in enumerate(proposal):
            for i,pos in pl:
                g=gs[i]
                pixels[j*rh:(j+1)*rh,pos-left:pos-left+g['width']]|=g['mask']>0
        d=distance(pixels);close=d<=1.5
        good=int((close&key).sum())
        bad=int((pixels&(dt>2.4)).sum())
        outer=int((close&target&~key).sum())
        score=2*good+.68*outer+int(((d<=2.4)&key).sum())-.68*bad-.09*pixels.sum()
        pr=float((dt[pixels&eye]<=1.5).mean()) if (pixels&eye).any() else 0.
        rc=float(close[target&eye].mean()) if (target&eye).any() else 0.
        return score,good,bad,outer,2*pr*rc/max(1.e-6,pr+rc)
    before=rate([v['old'] for v in selected])
    best=None;memo={}
    for pair,n in candidates:
        if pipe._cancel():raise InterruptedError()
        if len(pair)>count:continue
        if any(not t.strip() or t!=t.strip() or '  ' in t for t in pair):continue
        if any(c not in by_char or c in '・‥･【】' for t in pair for c in t):continue
        proposal=[]
        for j,t in enumerate(pair):
            if (j,t) not in memo:
                v=selected[j];l,end=v['l'],v['end'];opts=v['opts']
                token=[by_char[c] for c in t];width=sum(gs[i]['width'] for i in token)
                winner=None
                if 0<width<=w*.92:
                    for offset in range(-4,5):
                        start=cx-width//2+offset;stop=start+width
                        if start<l or stop>end:continue
                        if start<x-p['template_margin'] or stop>x+w+p['template_margin']:continue
                        pre=solve(pipe,l,start,v['prev'],t,[[(i,s) for i,s in opts[k] if l+k+gs[i]['width']<=start] for k in range(start-l)],p)
                        if not pre and start!=l:continue
                        post=solve(pipe,stop,end,t,v['after'],opts[stop-l:],p)
                        if not post and stop!=end:continue
                        q=start;middle=[];hit=cost=0.
                        for i in token:
                            g=gs[i];middle.append((i,q));pos=q-left
                            d=dt[j*rh:(j+1)*rh,pos:pos+g['width']][g['mask']>0]
                            hit+=float((d<=1.5).sum());cost+=float((d>2.4).sum())+p['custom_penalty']*(g['char'] in p['custom_chars'])
                            q+=g['width']
                        val=hit-.85*cost-abs(offset)*.6
                        if hit>=4 and val>1 and (winner is None or val>winner[0]):
                            winner=(val,pre+middle+post)
                memo[j,t]=winner
            choice=memo[j,t]
            if choice is None:break
            proposal.append(choice[1])
        if len(proposal)!=len(pair):continue
        if len(pair)<count:proposal.append(selected[-1]['old'])
        score,good,bad,outer,fit=rate(proposal)
        if fit<p['template_min_fit'] or fit+p['template_strength']<before[4]:continue
        if good<before[1]+1 or outer<before[3]-4 or bad>before[2]+.50*(good-before[1])+3:continue
        rank=score+n
        if best is None or rank>best[0]:
            best=(rank,pair,proposal,good)
    if best is None:return None
    _,pair,proposal,good=best
    return pair,[(v,pl) for v,pl in zip(selected[:len(pair)],proposal)],before[1],good
