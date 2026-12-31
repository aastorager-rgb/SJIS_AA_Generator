"""Recompose only measured-width intervals. Reserved templates are hard boundaries."""
from functools import lru_cache
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from part_shape import analyse,expand
from sjis_refined_pipeline import orientation,DOT_DEFAULT
from placement_modes import legal,next_state

ROLES=('','lash','iris','left','right','chin','edge','seam','top')


@lru_cache(maxsize=1)
def model():
    f=Path(__file__).parent/'models'/'part_style.json'
    return json.loads(f.read_text('utf8'))

def style():
    data=model()['counts']
    return {name:{c:np.log1p(n)/np.log1p(max(row.values())) for c,n in row.items()}
            for name,row in data.items()}


def distance(mask):
    return cv2.distanceTransform(np.uint8(~mask),cv2.DIST_L2,3)


def constants(pipe,p):
    """HukuTemp priors are bounded, and only used inside the observed local role."""
    gs=pipe.glyphs
    priors=np.zeros((len(ROLES),len(gs)),np.float32)
    penalty=np.zeros(len(gs),np.float32)
    freq=style()
    for i,g in enumerate(gs):
        c=g['char'];ink=g['ink']
        if not c.strip():continue
        if len(c)!=1:
            penalty[i]=1e7
            continue
        if c in '△▽▼▲□■◇◆☆★◎' or (ink>pipe.font_size*2.7 and c not in freq['lash'] and c not in freq['iris']):
            penalty[i]=1e7
            continue
        penalty[i]=(.6+.24*g['overhang_ink']+p['ink_w']*g['excess_ink']
                    +p['width_w']*max(0,g['stroke_ratio']-1.35)*ink
                    +p['custom_penalty']*(c in p['custom_chars'])
                    +p['dot_penalty']*(c in DOT_DEFAULT)+1.7*(ink<=3)
                    +8*(c in '‥・･【】＇゜ﾞ冖￢')+1.8*(1-g['freq'])
                    +.8*g['hand_branch_cost']+.50*max(0,ink-1.7*g['width']))
        for k,name in enumerate(ROLES[1:],1):
            factor=min(1.8,p['eye_char_w']/24)*1.15 if k<=2 else .70
            priors[k,i]=freq[name].get(c,0)*min(9,ink)*factor
            if k>2:
                priors[k,i]-=3.4*g['hand_branch_cost']+max(0,ink-1.28*pipe.font_size)
                if c.isalnum() and c not in 'iljrYVvｉｌｊｒ丿丨ノ一':priors[k,i]-=8.
                if c in '冖￢┐┘└┌┴┬「」Ｌﾆニコロゴ':priors[k,i]-=7.
                if c in '"゛＂zｚ':priors[k,i]-=8.
                if ink<=4:priors[k,i]-=.6
    return priors,penalty


def solve(pipe,l,r,previous,suffix,choices,p):
    """Best exact cover for each prefix and trailing whitespace/dot state."""
    memo=[{} for _ in range(r-l+1)]
    memo[0][next_state(previous)]=(0.,None)
    for offset,opts in enumerate(choices):
        for state,(value,path) in memo[offset].items():
            for i,score in opts:
                g=pipe.glyphs[i];c=g['char']
                if not legal(c,l+offset,state):continue
                end=offset+g['width'];ns=next_state(c)
                new=value+score-(p['dot_penalty'] if state==2 and c.startswith('.') else 0.)
                if new>memo[end].get(ns,(-1e20,None))[0]:
                    memo[end][ns]=(new,((i,l+offset),path))
    finals=[v for s,v in memo[-1].items() if legal(suffix,r,s)]
    if not finals:return []
    _,path=max(finals,key=lambda v:v[0]);pl=[]
    while path:
        item,path=path;pl.append(item)
    return pl[::-1]


def options(pipe,data,old,roles,cache):
    priors,penalty=cache
    w=data.shape[-1];choices=[[] for _ in range(w)]
    device=pipe._device
    inputs=torch.as_tensor(data[None],dtype=torch.float32,device=device)
    integral=np.pad(np.cumsum([(roles==k).sum(0) for k in range(len(ROLES))],1),((0,0),(1,0)))
    with torch.inference_mode():
        for cw,ids in pipe.groups.items():
            if cw>w or cw>2*pipe.font_size:continue
            n=w-cw+1
            z=torch.nn.functional.conv2d(inputs,pipe.weights[cw])[0,:,0].cpu().numpy().T
            base=old[:n,ids]
            mass=(integral[:,cw:]-integral[:,:-cw]).T
            mass[:,0]=0
            scores=z-penalty[ids]+(mass/np.maximum(4,mass.sum(1,keepdims=True)))@priors[:,ids]
            scores+=.25*np.clip(base,-20,15)
            scores[base<-1e6]=-1e7
            # All ink glyphs with the same width have identical spacing transitions
            # except for '.', which is always made available separately.
            for j,i in enumerate(ids):
                char=pipe.glyphs[i]['char']
                if char in (' ','　','.'):
                    for k in range(n):
                        if base[k,j]>-1e6:choices[k].append((i,float(scores[k,j]) if char=='.' else -.02))
                    scores[:,j]=-1e7
            best=scores.argmax(1)
            for k,j in enumerate(best):
                if scores[k,j]>-1e5:choices[k].append((ids[j],float(scores[k,j])))
    return choices


def grade(pipe,pl,l,ref,main,weight,background,seam,tip):
    """Measure the proposed glyph skeleton independently of the fitting score."""
    mask=np.zeros_like(ref);small=0
    for i,x in pl:
        g=pipe.glyphs[i]
        mask[:,x-l:x-l+g['width']]|=g['mask']>0
        small+=int(0<g['ink']<=3)
    dg=distance(mask);extra=distance(ref)
    ok=dg<=1.5
    gain=(weight*((dg<=2.4)*.4+ok*.6)).sum()
    spill=(mask&(extra>1.5)).sum()
    score=gain-.98*spill-.28*small-.14*mask.sum()
    return (score,int((ok&main).sum()),int((ok&background).sum()),int(spill),
            int((ok&ref).sum()),int((ok&seam).sum()),int((ok&tip).sum()))


def recompose(pipe,binary,rgb,eyes,mouth,hand,jaw_hint,mesh,detail,rows,row_scores,p):
    mode=p['part_mode'];rh=pipe.row_height
    changes=dict(eye=0,jaw=0,hand=0)
    report=dict(mode=mode,changes=changes,spans=[],rejected=0)
    if mode=='끄기' or (mode=='균형' and not p['mesh_enabled']) or not p['use_roi']:
        report['skip']='disabled'
        return report,{}
    if not (p['part_auto'] or eyes.any() or hand.any() or jaw_hint.any()):
        report['skip']='no region'
        return report,{}
    labels,role,layers,info=analyse(binary,rgb,eyes,mouth,hand,jaw_hint,mesh,detail,rh,p)
    report.update(info)
    main=layers['part_main'];weak=layers['part_detail']
    if not main.any():return report,layers
    bold=mode=='형태 우선'
    cache=constants(pipe,p);gs=pipe.glyphs
    scale=np.array([0,p['part_eye_w'],p['part_jaw_w'],p['part_hand_w']],np.float32)[labels]
    ref=binary>0
    weight=np.where(weak,p['part_detail'],1.).astype(np.float32)
    weight+=scale*main*(1.55 if bold else 1.05)
    weight+=scale*np.isin(role,[2,7,8])*.42
    weight[mesh&ref]=np.maximum(weight[mesh&ref],2.)
    # Reward proximity and tangent agreement. Long strokes are allowed a small
    # offset. Islands far from supported ink carry an explicit density cost.
    near=np.maximum(0,1-distance(ref)/3.3)
    strong=np.maximum(0,1-distance(main)/(4.4 if bold else 3.8))
    co,si,_=orientation(binary,7)
    density=np.where(labels==1,p['roi_den_w'],p['density_w'])
    affinity=near*1.94+strong*(.52 if bold else .37)-(.99+.52*density)
    data=np.stack((affinity,.67*co*near,.67*si*near,ref*weight*1.06)).astype(np.float32)
    report['candidates']=0
    windows=[];report['pairs']=[]
    for r,row in enumerate(rows):
        if pipe._cancel():raise InterruptedError()
        sy=slice(r*rh,(r+1)*rh);anchors=set(pipe._anchor_rows.get(r,[]))
        if not row or not main[sy].any():continue
        # Do not cross a template, a mouth, or a manually protected stroke.
        blocked=(mouth[sy]|(mesh[sy]&~jaw_hint[sy])|(eyes[sy] if not p['part_eye_w'] else False)|
                 (hand[sy] if not p['part_hand_w'] else False)).any(0)
        active=cv2.dilate(np.uint8(main[sy].any(0))[None,:],np.ones((1,11),np.uint8))[0]>0
        spans=[];start=None
        for j,(i,x) in enumerate(row):
            t=slice(x,x+gs[i]['width'])
            usable=((i,x) not in anchors and active[t].any() and not blocked[t].any())
            if usable and start is None:start=j
            if not usable and start is not None:
                spans.append((start,j));start=None
        if start is not None:spans.append((start,len(row)))
        for a,b in reversed(spans):
            original=row[a:b];l=original[0][1];i,x=original[-1];end=x+gs[i]['width']
            sx=slice(l,end);sel=np.s_[sy,sx]
            if main[sel].sum()<3 or end>binary.shape[1]:continue
            report['candidates']+=1
            prev=gs[row[a-1][0]]['char'] if a else ''
            after=gs[row[b][0]]['char'] if b<len(row) else ''
            opts=options(pipe,data[:,sy,sx],row_scores[r][sx],role[sel],cache)
            if (labels[sel]==1).any() and not (labels[sel]==3).any():
                windows.append(dict(r=r,l=l,end=end,opts=opts,old=original,prev=prev,after=after))
            seam=layers['part_seam'][sel];tip=layers['part_tip'][sel]
            args=(l,ref[sel],main[sel],weight[sel],ref[sel]&(labels[sel]==0),seam,tip)
            old=grade(pipe,original,*args);new=old;alt=original
            focus=seam|tip
            special=None
            if focus.sum()>=5:
                guide=data[:,sy,sx].copy()
                guide[3]+=focus*1.35
                special=options(pipe,guide,row_scores[r][sx],role[sel],cache)
            for cost in ((0.,.41,.77,-1.) if special else (0.,.41,.77)):
                trial=special if cost<0 else opts if not cost else [[(i,s-gs[i]['ink']*cost) for i,s in a0] for a0 in opts]
                proposal=solve(pipe,l,end,prev,after,trial,p)
                if not proposal or proposal==original or proposal==alt:continue
                value=grade(pipe,proposal,*args)
                slack=3 if bold else 1
                if not bold and (labels[sel]==2).any() and value[1]-old[1]<=1 and value[3]>=old[3]:continue
                if (value[0]<=new[0]+.25 or value[1]<old[1] or value[2]+slack<old[2]
                    or value[3]>old[3]+slack+max(0,value[1]-old[1])*(.82 if bold else .36)
                    or value[4]+slack<old[4] or value[5]<old[5] or value[6]<old[6]):continue
                new=value;alt=proposal
            if alt==original:
                report['rejected']+=1;continue
            row[a:b]=alt
            kind=('','eye','jaw','hand')[np.bincount(labels[sel][main[sel]]).argmax()]
            changes[kind]+=1
            report['spans'].append(dict(row=r,x=int(l),end=int(end),kind=kind,
                                        before=old[1],after=new[1]))
    if (windows and p['feature_mode']!='끄기' and p['feature_parts']
            and p['template_stage']=='눈 우선 배치' and p['eye_char_w']>0 and p['part_eye_w']>=.5):
        from part_eyes import choose
        used=set()
        for item in info['eyes']:
            if item['centre'] is None:continue
            x,y,w,h=item['box']
            if any(y<(r+1)*rh and r*rh<y+h and xx<x+w and xx+gs[i]['width']>x
                   for r,a in pipe._anchor_rows.items() for i,xx in a):continue
            found=choose(pipe,item['box'],item['centre'],role,ref,windows,model(),p)
            if found is None:continue
            pair,proposed,before,after=found
            def valid(v,pl):
                row=rows[v['r']]
                prefix=[(i,z) for i,z in row if z<v['l']]
                suffix=[(i,z) for i,z in row if z>=v['end']]
                text=''.join(gs[i]['char'] for i,_ in prefix+pl+suffix)
                return (v['r'],v['l']) not in used and '  ' not in text and not text.startswith(' ')
            if not all(valid(v,pl) for v,pl in proposed):continue
            for v,pl in proposed:
                r,l,end=v['r'],v['l'],v['end'];used.add((r,l))
                row=rows[r]
                rows[r]=[(i,z) for i,z in row if z<l]+pl+[(i,z) for i,z in row if z>=end]
                match=next((s for s in report['spans'] if s['row']==r and s['x']==l),None)
                if match is None:
                    match=dict(row=r,x=l,end=end,kind='eye')
                    report['spans'].append(match);changes['eye']+=1
                match.pop('before',None);match.pop('after',None)
                match['pattern']=True
            report['pairs'].append(dict(box=item['box'],pattern=pair,before=before,after=after))
    if p['bg_mode'].startswith('0'):
        for r in {s['row'] for s in report['spans']}:
            row=rows[r]
            while row and not gs[row[-1][0]]['char'].strip() and row[-1] not in pipe._anchor_rows.get(r,[]):row.pop()
    return report,layers
