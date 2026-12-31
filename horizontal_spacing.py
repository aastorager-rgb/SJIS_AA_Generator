"""Bounded cumulative target/serialized-position error, using quiet gap symbols."""
import math
from functools import reduce
import numpy as np
from feature_templates import exact_gap,advance
VERTICAL=set('il!ｉｌ')
LOUD=set('‥・･')

def bounded_rows(rows,font,tolerance):
    unit=reduce(math.gcd,[advance(font,c) for c in ['　',' ','.']]);out=[];changes=[]
    for r in rows:
        x=r['x'];choices=[v for v in range(max(0,x-tolerance),x+tolerance+1) if v%unit==0]
        nx=min(choices,key=lambda v:(abs(v-x),v)) if choices else x
        out.append(dict(r,x=nx))
        if nx!=x:changes.append(dict(row=r['row'],source_x=x,placed_x=nx,error=nx-x))
    return out,changes

def adjust(pipe,placements,stripe,protected,p,scores=None,anchors=()):
    limit=p['x_tolerance']
    if not placements or limit==0:return placements,[]
    w=stripe.shape[1];fixed={(x,i) for i,x in anchors};steps=[];j=0
    def gaplike(i,x):
        g=pipe.glyphs[i];token=g['char']
        if (x,i) in fixed:return False
        if not token.strip():return True
        if p['bg_mode'].startswith('1') and p['tone_weight']>0 and token=='.':return False
        if token and all(c in LOUD|{'.'} for c in token) and not protected[:,x:x+g['width']].any():
            ref=stripe[:,x:min(w,x+g['width'])]
            return not ref.any() or (ref.shape==g['mask'].shape and float(((ref>0)&(g['mask']>0)).sum())/max(1,g['ink'])<.2)
        return False
    while j<len(placements):
        i,x=placements[j];g=pipe.glyphs[i]
        if gaplike(i,x):
            end=x+g['width'];k=j+1
            while k<len(placements) and gaplike(*placements[k]):end=placements[k][1]+pipe.glyphs[placements[k][0]]['width'];k+=1
            steps.append(('gap',x,end,None));j=k
        else:steps.append(('glyph',x,x+g['width'],i));j+=1
    bychar={g['char']:i for i,g in enumerate(pipe.glyphs)}
    # State is the actual output cursor, so errors cannot accumulate once per gap.
    states={(0,''):(0.,[],[])}
    for kind,source_x,source_end,index in steps:
        new={}
        for (cursor,last),(cost,path,changes) in states.items():
            if abs(cursor-source_x)>limit:continue
            if kind=='gap':
                for end in range(max(cursor,source_end-limit),min(w,source_end+limit)+1):
                    gap=exact_gap(pipe,cursor,end,last,allow_dots=True)
                    if gap is None:continue
                    xp=cursor;items=[]
                    for c in gap:items.append((bychar[c],xp));xp+=pipe.glyphs[bychar[c]]['width']
                    value=cost+5*gap.count('.')+.3*abs(end-source_end)+.001*len(gap)
                    state=(end,gap[-1:] if gap else last)
                    if state not in new or value<new[state][0]:new[state]=(value,path+items,changes)
            else:
                original=pipe.glyphs[index];ids=[index]
                if original['char'] in VERTICAL and (source_x,index) not in fixed:ids+=[bychar[c] for c in VERTICAL if c in bychar and abs(pipe.glyphs[bychar[c]]['width']-original['width'])<=limit]
                for i in set(ids):
                    g=pipe.glyphs[i];end=cursor+g['width'];token=g['char']
                    if end>w or abs(end-source_end)>limit or token.startswith(' ') and (cursor==0 or last==' '):continue
                    if (source_x,index) in fixed and (i!=index or cursor!=source_x):continue
                    # A narrower vertical substitute must still fit the actual target.
                    loss=0. if scores is None else max(0,float(scores[source_x,index])-float(scores[cursor,i]))*.2
                    value=cost+.3*abs(cursor-source_x)+loss+(.3 if i!=index else 0.)
                    change=[] if i==index and cursor==source_x else [dict(source_x=source_x,x=cursor,error=cursor-source_x,before=original['char'],after=token)]
                    state=(end,token[-1:])
                    if state not in new or value<new[state][0]:new[state]=(value,path+[(i,cursor)],changes+change)
        if not new:return placements,[]
        states=new
    _,result,changes=min(states.values(),key=lambda v:v[0]);return result,changes
