"""Multirow AA feature matching at text-realizable positions.

Templates retain complete glyphs and row offsets. Proposals are spliced into the
serialized text with exact advance widths; a pixel guard protects surrounding art.
"""
from pathlib import Path
import json,hashlib,math
import numpy as np,cv2
from PIL import Image,ImageDraw

MODES=['끄기','원형 템플릿','템플릿 + 문자 조정']
PAD=3
def advance(font,s):return sum(max(1,round(font.getlength(c))) for c in s)
def layout(record,font):
    prefixes=record.get('source_prefixes')
    metrics=record.get('prefix_metrics')
    xs=[sum(advance(font,c)*count for c,count in row.items()) for row in metrics] if metrics is not None else [advance(font,s) for s in prefixes] if prefixes else [round(r['x']*font.size/16) for r in record['rows']]
    xmin=min(xs)
    return [dict(row=r['row'],x=x-xmin,text=r['text']) for r,x in zip(record['rows'],xs)]
def raster(rows,font,rh):
    w=max(r['x']+advance(font,r['text']) for r in rows);h=(max(r['row'] for r in rows)+1)*rh
    im=Image.new('L',(w+PAD*2,h+PAD*2));d=ImageDraw.Draw(im)
    for row in rows:
        x=row['x']+PAD
        for c in row['text']:
            d.text((x,row['row']*rh+PAD),c,font=font,fill=255);x+=advance(font,c)
    return np.array(im)
def skeleton(alpha):
    from sjis_refined_pipeline import thin_image
    return thin_image(np.uint8(alpha>80)*255)>0
def near(binary):return cv2.distanceTransform(np.uint8(~binary),cv2.DIST_L2,3)<=1.5
def f1(a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:return 0.
    precision=float((a&near(b)).sum())/n;recall=float((b&near(a)).sum())/m
    return 2*precision*recall/max(1e-9,precision+recall)
def crop(a,x,y,w,h,fill=0):
    out=np.full((h,w),fill,a.dtype);x1=max(0,x);y1=max(0,y);x2=min(a.shape[1],x+w);y2=min(a.shape[0],y+h)
    if x2>x1 and y2>y1:out[y1-y:y2-y,x1-x:x2-x]=a[y1:y2,x1:x2]
    return out

def exact_gap(pipe,start,end,previous='',following='',allow_dots=True):
    """Prefer spaces; dots are used only where exact proportional widths need them."""
    if end<start:return None
    chars=['　',' ','.'] if allow_dots else ['　',' ']
    # Odd 12px gaps are handled by bounded placement/width alternatives,
    # never by adding conspicuous middle-dot characters.
    widths={c:advance(pipe.font,c) for c in chars};states={(start,previous.endswith(' ')):(0.,'')}
    for x in range(start,end):
        for half in [False,True]:
            if (x,half) not in states:continue
            cost,text=states[x,half]
            for c,cw in widths.items():
                if x+cw>end or c==' ' and (x==0 or half):continue
                value=cost+(.01 if c.isspace() else 7. if c=='･' else 3.);state=(x+cw,c==' ')
                if state not in states or value<states[state][0]:states[state]=(value,text+c)
    valid=[v for (x,half),v in states.items() if x==end and not(half and following.startswith(' '))]
    return min(valid,key=lambda z:z[0])[1] if valid else None

def splice(pipe,text,rows,row0,x0,mask):
    """Keep the x position of all suffix glyphs; reject unrepresentable gaps."""
    lines=text.split('\n');h,w=mask.shape;rh=pipe.row_height;active={row0+r['row']:r for r in rows}
    affected=set(np.where(mask.any(1))[0]//rh)|set(active)
    for r in sorted(affected):
        if not 0<=r<len(lines):return None
        stripe=mask[r*rh:(r+1)*rh];xs=np.where(stripe.any(0))[0];item=active.get(r)
        lo=int(xs[0]) if xs.size else w;hi=int(xs[-1])+1 if xs.size else 0
        if item:lo=min(lo,x0+item['x']);hi=max(hi,x0+item['x']+advance(pipe.font,item['text']))
        if lo<0 or hi>w:return None
        chars=list(lines[r]);positions=np.r_[0,np.cumsum([advance(pipe.font,c) for c in chars])]
        a=next((i for i,c in enumerate(chars) if positions[i+1]>lo),len(chars))
        b=next((i for i,c in enumerate(chars) if positions[i]>=hi),len(chars))
        # Adjacent blank runs may be re-encoded without moving surrounding ink.
        # A longer blank interval often admits the exact full/half-space widths
        # that a 1-3px residual at the ROI boundary cannot represent.
        while a>0 and chars[a-1].isspace():a-=1
        while b<len(chars) and chars[b].isspace():b+=1
        left=''.join(chars[:a]);right=''.join(chars[b:]);start=int(positions[a]);end=max(hi,int(positions[b]))
        if item:
            at=x0+item['x'];token=item['text'];before=exact_gap(pipe,start,at,left,token)
            after=exact_gap(pipe,at+advance(pipe.font,token),end,token,right) if right else ''
            if before is None or after is None:return None
            middle=before+token+after
        else:
            middle=exact_gap(pipe,start,end,left,right) if right else ''
            if middle is None:return None
        lines[r]=left+middle+right
    candidate='\n'.join(lines)
    if '  ' in candidate or any(s.startswith(' ') for s in lines):return None
    try:candidate.encode('cp932')
    except UnicodeError:return None
    return candidate

class TemplateBank:
    def __init__(self,path,font,rh,chars,x_tolerance=0):
        raw=Path(path).read_bytes();self.digest=hashlib.sha256(raw).hexdigest();data=json.loads(raw.decode('utf-8'))
        self.provenance=data.get('provenance',{});self.templates=[];self.skipped=0
        self.palette_roles=data.get('palette_roles',{})
        self.small_eye_chars={r['text'] for t in data['templates'] if t.get('origin')=='palette' for r in t['rows'] if len(r['text'])==1}
        for record in data['templates']:
            if not record.get('approved',False):continue
            if any(c not in chars for r in record['rows'] for c in r['text']):self.skipped+=1;continue
            rows=layout(record,font)
            if x_tolerance:
                from horizontal_spacing import bounded_rows
                rows,changes=bounded_rows(rows,font,x_tolerance);record=dict(record,horizontal_adjustments=changes)
            alpha=raster(rows,font,rh);sk=skeleton(alpha)
            yy,xx=np.where(sk)
            if not len(xx):continue
            self.templates.append(dict(record=record,rows=rows,alpha=alpha,sk=sk,near=near(sk),bbox=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)))

def _score(proposal,x,y,target,target_near,roi,target_count=None):
    sk=proposal['sk'];ph,pw=sk.shape;ref=crop(target,x,y,pw,ph);inside=crop(roi,x,y,pw,ph)
    raw=proposal['alpha']>80
    # roi includes the explicitly configured fringe around the painted feature.
    # The final renderer separately guards every pixel outside that boundary.
    if (raw&inside).sum()/max(1,raw.sum())<.88:return None
    precision=float((sk&crop(target_near,x,y,pw,ph)).sum())/max(1,int(sk.sum()))
    recall=float((ref&proposal['near']).sum())/max(1,int(target.sum()) if target_count is None else target_count)
    return 2*precision*recall/max(1e-9,precision+recall)

def _substitutes(pipe,char,kind,row_index,position_zone=None):
    original=next((g for g in pipe.glyphs if g['char']==char),None)
    if original is None or char.isspace():return []
    extra=getattr(pipe,'_feature_roles',{});eyes=set(original.get('eye_regions',[]))|set(extra.get(char,[]));mouth=set('()（）_＿-ｰー─―‐oＯωДдﾏマァｧ▽∨○口')
    small=getattr(pipe,'_small_eye_chars',set())
    result=[]
    for g in pipe.glyphs:
        c=g['char']
        if len(c)!=1 or c==char or c.isspace() or g['width']!=original['width']:continue
        if kind=='mouth':ok=c in mouth and char in mouth
        elif kind=='small_eye' and char in small:ok=c in small
        elif position_zone is not None:ok=position_zone in g.get('eye_regions9',[]) and position_zone in original.get('eye_regions9',[])
        elif eyes:ok=bool(eyes&(set(g.get('eye_regions',[]))|set(extra.get(c,[]))))
        else:ok=c in 'xｘrｒjｊfｆvVＶｖ' and char in 'xｘrｒjｊfｆvVＶｖ'
        if ok and g['stroke_ratio']<=max(2.0,original['stroke_ratio']+.35):result.append(g)
    return [g['char'] for g in sorted(result,key=lambda g:-g['freq'])[:32]]

def adapt(pipe,proposal,x,y,target,tn,roi,p):
    rows=[dict(r) for r in proposal['rows']];best=dict(proposal);target_count=int(target.sum());score=_score(best,x,y,target,tn,roi,target_count);edits=[];used=set()
    count=sum(not c.isspace() for r in rows for c in r['text']);budget=min(p['template_max_edits'],max(1,(count+2)//3))
    for _ in range(budget):
        winner=None
        for ri,row in enumerate(rows):
            for ci,char in enumerate(row['text']):
                if pipe._cancel():raise InterruptedError()
                if (ri,ci) in used:continue
                kind=proposal['record']['kind']
                if kind=='eye' and proposal['record']['height_rows']==1 and proposal['record'].get('part')=='complete':kind='small_eye'
                zone=None
                if kind=='eye' and p.get('eye_region_layout')=='크기별 3단계':
                    from palette_assemblies import row_roles
                    role=row_roles(proposal['record'])[ri];band={'upper':0,'middle':1,'lower':2}.get(role)
                    if band is not None:
                        width=max(r['x']+advance(pipe.font,r['text']) for r in rows)
                        center=row['x']+advance(pipe.font,row['text'][:ci])+advance(pipe.font,char)/2
                        zone=3*band+(0 if center<width*.3 else 2 if center>=width*.7 else 1)
                for repl in _substitutes(pipe,char,kind,ri,zone):
                    rr=[dict(r) for r in rows];rr[ri]['text']=row['text'][:ci]+repl+row['text'][ci+1:]
                    alpha=raster(rr,pipe.font,pipe.row_height);sk=skeleton(alpha);test=dict(proposal,rows=rr,alpha=alpha,sk=sk,near=near(sk))
                    value=_score(test,x,y,target,tn,roi,target_count)
                    if value is not None and value>(winner[0] if winner else score)+.005:winner=(value,test,ri,ci,char,repl)
        if winner is None:break
        score,best,ri,ci,char,repl=winner;rows=best['rows'];used.add((ri,ci));edits.append(dict(row=rows[ri]['row'],index=ci,before=char,after=repl))
    return best,edits,score

def refine(pipe,text,binary,eye_mask,mouth_mask,p,cancel=lambda:False):
    from sjis_refined_pipeline import render_text
    if p['feature_mode']=='끄기':return text,[],None
    path=Path(p['template_path'])
    if not path.exists():raise FileNotFoundError('눈·입 템플릿 자료가 없습니다: '+str(path))
    chars={g['char'] for g in pipe.glyphs if len(g['char'])==1};key=(str(path),path.stat().st_mtime_ns,str(p['font_path']),Path(p['font_path']).stat().st_mtime_ns,pipe.font_size,pipe.row_height,tuple(sorted(chars)))
    key=key+(p['x_tolerance'],)
    if getattr(pipe,'_template_key',None)!=key:pipe._template_bank=TemplateBank(path,pipe.font,pipe.row_height,chars,p['x_tolerance']);pipe._template_key=key
    bank=pipe._template_bank;h,w=binary.shape;rh=pipe.row_height;records=[]
    source_choice=p.get('template_sources','HukuTemp + 강좌·팔레트')
    active=[t for t in bank.templates if source_choice=='HukuTemp + 강좌·팔레트' or (t['record'].get('origin','huku')=='huku')==(source_choice=='HukuTemp')]
    from palette_assemblies import selected
    active=[t for t in active if selected(t['record'],p.get('eye_style','혼합'))]
    pipe._feature_roles=bank.palette_roles if source_choice!='HukuTemp' else {}
    pipe._small_eye_chars=bank.small_eye_chars if source_choice!='HukuTemp' else set()
    for kind,mask in [('eye',eye_mask),('mouth',mouth_mask)]:
        n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(mask),8)
        for label in range(1,n):
            if cancel():raise InterruptedError()
            x,y,bw,bh,area=stats[label].tolist();roi=labels==label;target=(binary>0)&roi
            item=dict(kind=kind,roi=[x,y,bw,bh],status='fallback',target_ink=int(target.sum()))
            if target.sum()<3:item['reason']='목표 선이 너무 적음';records.append(item);continue
            margin=p.get('template_margin',3);item['margin_px']=margin
            tn=near(target);base_rgb=render_text(text,pipe.font,h,w,rh);base_sk=skeleton(255-base_rgb.min(2));guard=cv2.dilate(np.uint8(roi),np.ones((2*margin+1,2*margin+1),np.uint8))>0
            base_fit=f1(base_sk&guard,target);ranked=[];yy,xx=np.where(target);tw=int(xx.max()-xx.min()+1);th=int(yy.max()-yy.min()+1)
            item['scale']='small' if th<=rh*1.15 else 'medium' if th<=rh*4.2 else 'large'
            if kind=='eye' and item['scale']=='large':
                item.update(reason='큰 눈은 기존 곡선 매칭 유지',base_fit=base_fit);records.append(item);continue
            for proposal in active:
                if cancel():raise InterruptedError()
                if proposal['record']['kind']!=kind:continue
                if proposal['record'].get('part')=='iris_lower' and th>rh*1.1:continue
                bx,by,ex,ey=proposal['bbox']
                if not .35<=(ex-bx)/max(1,tw)<=2.2 or not .35<=(ey-by)/max(1,th)<=2.5:continue
                center=(int(xx.min())+int(xx.max()))/2;guess=round(center-(bx+ex-1)/2)+PAD
                for row0 in range(max(0,y//rh-1),min(p['text_lines']-max(r['row'] for r in proposal['rows']), (y+bh)//rh+1)):
                    py=row0*rh-PAD
                    if py+ey<y or py+by>y+bh:continue
                    for x0 in range(max(0,guess-9),min(w,guess+10)):
                        score=_score(proposal,x0-PAD,py,target,tn,guard,item['target_ink'])
                        if score is not None and score>=p['template_min_fit']*.85:ranked.append((score,row0,x0,proposal))
            ranked.sort(key=lambda v:-v[0]);item.update(base_fit=base_fit,eligible_placements=len(ranked))
            # Retain distinct shapes, not twelve near-identical positions of one template.
            shortlist=[];per_id={};unplaceable=0
            for value,row0,x0,proposal in ranked:
                ident=proposal['record']['id'];count=per_id.get(ident,0)
                if count>=2:continue
                # Rank realizable text placements. The two best raster positions
                # may both require a 1px gap no legal space sequence can express.
                probe=splice(pipe,text,proposal['rows'],row0,x0,guard)
                if probe is None:
                    unplaceable+=1;continue
                # A width can be serialized using visible gap dots, yet those
                # dots may fall outside the permitted ROI. Such placements must
                # not consume the two candidate slots of this template.
                probe_rgb=render_text(probe,pipe.font,h,w,rh)
                if ((probe_rgb!=base_rgb).any(2)&~guard).any():
                    unplaceable+=1;continue
                shortlist.append((value,row0,x0,proposal));per_id[ident]=count+1
                if len(shortlist)>=20:break
            item['unplaceable_positions']=unplaceable
            choices=[]
            for score,row0,x0,proposal in shortlist:
                edits=[]
                if p['feature_mode']=='템플릿 + 문자 조정':proposal,edits,score=adapt(pipe,proposal,x0-PAD,row0*rh-PAD,target,tn,guard,p)
                choices.append((score,row0,x0,proposal,edits))
            choices.sort(key=lambda v:-(v[0]+p['template_strength']*(1-.08*len(v[4]))))
            item['best_fit']=choices[0][0] if choices else None;item['reason']='모양·크기에 맞는 템플릿 없음'
            for score,row0,x0,proposal,edits in choices:
                if cancel():raise InterruptedError()
                if score<p['template_min_fit']:continue
                cand=splice(pipe,text,proposal['rows'],row0,x0,guard)
                if cand is None:item['reason']='주변 문자 위치를 보존하는 폭 조합 없음';continue
                rgb=render_text(cand,pipe.font,h,w,rh)
                if ((rgb!=base_rgb).any(2)&~guard).any():item['reason']='허용 여백 밖의 획이 바뀌어 제외';continue
                actual=f1(skeleton(255-rgb.min(2))&guard,target)
                bonus=p['template_strength']*(1-.08*len(edits))
                if actual<p['template_min_fit'] or actual+bonus<base_fit+.005:item['reason']='기존 매칭보다 적용 기준이 낮음';continue
                if cand==text:item['reason']='기존 결과와 같음';continue
                text=cand;item.update(status='applied',reason='원문 형태 유지 및 허용 여백 밖 픽셀 보존',template_id=proposal['record']['id'],template_rows=proposal['rows'],row_start=row0,x_start=x0,edits=edits,fit=actual,fit_change=actual-base_fit,sources=proposal['record'].get('sources',[]));break
            records.append(item)
    return text,records,dict(sha256=bank.digest,source_choice=source_choice,eligible_templates=len(active),skipped_templates=bank.skipped,provenance=bank.provenance)
