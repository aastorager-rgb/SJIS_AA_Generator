"""Legacy placement intentions with exact, serializable proportional spacing."""
import numpy as np
from palette_roles import PURE_H,PURE_V
def candidates(pipe,scores,p):
    k=min(int(p['top_k']),scores.shape[1]);top=np.argpartition(scores,-k,axis=1)[:,-k:]
    special=[i for i,g in enumerate(pipe.glyphs) if g['char'] in PURE_H|PURE_V|set([' ','　','.'])]
    return [np.unique(np.r_[row,special]).tolist() for row in top]
def next_state(token):return 1 if token.endswith(' ') else (2 if token.endswith('.') else 0)
def legal(token,x,state):return not(token.startswith(' ') and (x==0 or state==1))
def text(pipe,pl):return ''.join(pipe.glyphs[i]['char'] for i,x in pl)
def sequential(pipe,scores,stripe,roi,p):
    w=len(scores);opts=candidates(pipe,scores,p);pl=[];x=0;state=0
    force=not p['bg_mode'].startswith('0') and p['tone_weight']>0
    ink=np.where((stripe>0).any(0))[0];last=w if force else (int(ink[-1])+1 if ink.size else 0)
    while x<last:
        if pipe._cancel():raise InterruptedError()
        end=min(w,x+max(48,max(pipe.glyphs[i]['width'] for i in opts[x])))
        dp={(x,state):(0.,[])}
        for pos in range(x,end):
            for st in range(3):
                if (pos,st) not in dp:continue
                val,path=dp[pos,st]
                for i in opts[pos]:
                    g=pipe.glyphs[i];token=g['char'];nxt=pos+g['width']
                    if nxt>end or not legal(token,pos,st):continue
                    ns=next_state(token);v=val+float(scores[pos,i])-(p['dot_penalty'] if st==2 and token.startswith('.') else 0)
                    if (nxt,ns) not in dp or v>dp[nxt,ns][0]:dp[nxt,ns]=(v,path+[(i,pos)])
        # Commit the first token of a bounded look-ahead plan. No free pixel skips.
        tail=np.r_[np.cumsum((stripe[:,x:end]/255.).sum(0)[::-1])[::-1],0]
        plans=[(v-p['missing_w']*tail[pos-x],pos,path) for (pos,st),(v,path) in dp.items() if path]
        if not plans:break
        if force:
            longest=max(pos for _,pos,_ in plans);plans=[r for r in plans if r[1]==longest]
        _,_,path=max(plans,key=lambda a:(a[0],a[1]));i,pos=path[0];pl.append((i,x));g=pipe.glyphs[i];state=next_state(g['char']);x+=g['width']
    if not force:
        while pl and not pipe.glyphs[pl[-1][0]]['char'].strip():pl.pop()
    return text(pipe,pl),pl
def gap(pipe,start,end,state,p):
    ids=[i for i,g in enumerate(pipe.glyphs) if g['char'] in [' ','　','.']];dp={(start,state):(0.,[])}
    for x in range(start,end):
        for st in range(3):
            if (x,st) not in dp:continue
            score,path=dp[x,st]
            for i in ids:
                g=pipe.glyphs[i];nxt=x+g['width'];c=g['char'];ns=next_state(c)
                if nxt>end or not legal(c,x,st):continue
                cost=score+(.01 if c.isspace() else 1+p['dot_penalty']*(1+(st==2)))
                if (nxt,ns) not in dp or cost<dp[nxt,ns][0]:dp[nxt,ns]=(cost,path+[(i,x)])
    valid=[(v,path,st) for (x,st),(v,path) in dp.items() if x==end]
    return min(valid,key=lambda r:r[0]) if valid else None
def score_priority(pipe,scores,stripe,roi,p):
    w=len(scores);opts=candidates(pipe,scores,p);proposals=[]
    for x,ids in enumerate(opts):
        for i in ids:
            g=pipe.glyphs[i]
            if g['char'].strip() and x+g['width']<=w and scores[x,i]>0:proposals.append((float(scores[x,i]),x,i))
    occupied=np.zeros(w,bool);anchors=[]
    for value,x,i in sorted(proposals,reverse=True):
        if pipe._cancel():raise InterruptedError()
        width=pipe.glyphs[i]['width']
        if occupied[x:x+width].any():continue
        occupied[x:x+width]=True;anchors.append((x,i))
    pl=[];cursor=0;state=0
    for x,i in sorted(anchors):
        token=pipe.glyphs[i]['char'];fit=gap(pipe,cursor,x,state,p)
        if fit is None:continue
        _,spaces,st=fit
        if not legal(token,x,st):continue
        pl.extend(spaces);pl.append((i,x));cursor=x+pipe.glyphs[i]['width'];state=next_state(token)
    if not p['bg_mode'].startswith('0') and p['tone_weight']>0:
        fit=gap(pipe,cursor,w,state,p)
        if fit is not None:pl.extend(fit[1])
    return text(pipe,pl),pl
