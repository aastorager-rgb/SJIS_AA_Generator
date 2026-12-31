"""Bounded native-grid feature planning followed by constrained row filling."""
import hashlib,time
from pathlib import Path
import cv2,numpy as np
from feature_templates import TemplateBank,PAD,advance,raster,skeleton,near,crop,adapt,exact_gap
from feature_metrics import descriptor,measure,objective

def proposal(rows,record,font,rh):
    a=raster(rows,font,rh);sk=skeleton(a);yy,xx=np.where(sk)
    if not len(xx):return None
    return dict(record=record,rows=rows,alpha=a,sk=sk,near=near(sk),bbox=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1))

def bank_for(pipe,p):
    path=Path(p['template_path']);chars={g['char'] for g in pipe.glyphs if len(g['char'])==1}
    key=(str(path),path.stat().st_mtime_ns,str(p['font_path']),Path(p['font_path']).stat().st_mtime_ns,pipe.font_size,pipe.row_height,tuple(sorted(chars)))
    key=key+(p['x_tolerance'],)
    if getattr(pipe,'_early_bank_key',None)!=key:
        pipe._early_bank=TemplateBank(path,pipe.font,pipe.row_height,chars,p['x_tolerance']);pipe._early_bank_key=key
    bank=pipe._early_bank;source=p['template_sources']
    active=[t for t in bank.templates if source=='HukuTemp + 강좌·팔레트' or (t['record'].get('origin','huku')=='huku')==(source=='HukuTemp')]
    from palette_assemblies import selected
    active=[t for t in active if selected(t['record'],p['eye_style'])]
    pipe._feature_roles=bank.palette_roles if source!='HukuTemp' else {};pipe._small_eye_chars=bank.small_eye_chars
    return bank,active

def descriptor_distance(a,b):
    return abs(np.log(max(1,a['width'])/max(1,b['width'])))+abs(np.log(max(1,a['height'])/max(1,b['height'])))+.25*abs(a['angle']-b['angle'])+.3*abs(a['lower_x']-b['lower_x'])

def candidates(pipe,active,target,kind,p):
    td=descriptor(target);eligible=[]
    for t in active:
        if t['record']['kind']!=kind:continue
        d=descriptor(t['sk'])
        if t['record'].get('part')=='iris_lower' and td['height']>pipe.row_height*1.1:continue
        if not .3<=d['width']/max(1,td['width'])<=2.3 or not .3<=d['height']/max(1,td['height'])<=2.5:continue
        eligible.append((descriptor_distance(d,td),t))
    eligible.sort(key=lambda v:v[0]);pool=[t for _,t in eligible]
    before=len(pool)
    if p['feature_filter']:pool=pool[:p['feature_candidates']]
    combo_count=0;family_count=0
    if p['feature_parts'] and kind=='eye' and p['feature_part_rule']=='실제 공통 하부':
        # Reintroduce observed alternative uppers excluded by the shortlist.
        # Reuse their complete source placement; identical lower text alone
        # cannot justify inventing a new position or crossing expression styles.
        seeds={(t['record'].get('lower_family'),t['record'].get('style'),len(t['rows'])) for t in pool if t['record'].get('lower_family')}
        ids={t['record']['id'] for t in pool}
        for _,t in eligible:
            r=t['record']
            if (r.get('lower_family'),r.get('style'),len(t['rows'])) in seeds and r['id'] not in ids:
                pool.append(t);ids.add(r['id']);family_count+=1
                if family_count>=32:break
    if p['feature_parts'] and kind=='eye' and p['feature_part_rule']=='폭 기반 실험 조합':
        # Whole upper assemblies retain their internal X/row relationships. Only
        # lower assemblies of equal row span and similar width are combined.
        multi=[t for _,t in eligible if len(t['rows'])>=2 and t['record'].get('part')!='iris_lower']
        seen={tuple((r['row'],r['x'],r['text']) for r in t['rows']) for t in pool}
        for upper in multi[:8]:
            for lower in multi[:8]:
                if upper is lower:continue
                if upper['record'].get('style')!=lower['record'].get('style') or upper['record'].get('expression','open')!=lower['record'].get('expression','open'):continue
                ur=upper['rows'];lr=lower['rows']
                if len(ur)!=len(lr) or ur[-1]['row']!=lr[-1]['row']:continue
                uw=upper['bbox'][2]-upper['bbox'][0];lw=lower['bbox'][2]-lower['bbox'][0]
                if not .7<=uw/max(1,lw)<=1.4:continue
                dx=round((upper['bbox'][0]+upper['bbox'][2]-lower['bbox'][0]-lower['bbox'][2])/2)
                rows=[dict(ur[0])]+[dict(r,x=r['x']+dx) for r in lr[1:]]
                offset=min(r['x'] for r in rows)
                rows=[dict(r,x=r['x']-offset) for r in rows]
                signature=tuple((r['row'],r['x'],r['text']) for r in rows)
                if signature in seen:continue
                seen.add(signature);ids=[upper['record']['id'],lower['record']['id']]
                rec=dict(upper['record'],id='mix_'+hashlib.sha256(repr(signature).encode()).hexdigest()[:12],origin='combination',part='complete',
                         part_sources=[dict(template_id=ids[0],rows=[ur[0]['row']]),dict(template_id=ids[1],rows=[r['row'] for r in lr[1:]],x_shift=dx)],
                         sources=upper['record'].get('sources',[])+lower['record'].get('sources',[]))
                t=proposal(rows,rec,pipe.font,pipe.row_height)
                if t:pool.append(t);combo_count+=1
                if combo_count>=32:break
            if combo_count>=32:break
    return pool,dict(before_filter=before,after_filter=min(before,p['feature_candidates']) if p['feature_filter'] else before,combinations=combo_count,family_variants=family_count,part_rule=p['feature_part_rule'],target_descriptor=td)

def scan(pipe,templates,target,roi,shifts,p):
    """Convolutions score translations once; all phases reuse those score maps."""
    yy,xx=np.where(roi);h,w=roi.shape;rh=pipe.row_height
    if not len(xx) or not target.any():return {s:[] for s in shifts},0
    margin=p['template_margin'];guard=cv2.dilate(np.uint8(roi),np.ones((2*margin+1,2*margin+1),np.uint8))>0
    # The local window still covers complete templates and their padded bearings.
    x0=max(-PAD,int(xx.min())-100);y0=max(-PAD,int(yy.min())-rh*5)
    x1=min(w+PAD,int(xx.max())+101);y1=min(h+PAD,int(yy.max())+rh*5+1)
    ref=crop(target,x0,y0,x1-x0,y1-y0).astype(np.float32);tn=crop(near(target),x0,y0,x1-x0,y1-y0).astype(np.float32)
    gm=crop(guard,x0,y0,x1-x0,y1-y0).astype(np.float32);count=max(1,int(target.sum()));out={s:[] for s in shifts};evaluated=0
    cx=(xx.min()+xx.max())/2
    for t in templates:
        if pipe._cancel():raise InterruptedError()
        sk=t['sk'].astype(np.float32);ph,pw=sk.shape
        if ph>ref.shape[0] or pw>ref.shape[1]:continue
        precision=np.clip(cv2.matchTemplate(tn,sk,cv2.TM_CCORR),0,None)/max(1,sk.sum())
        recall=np.clip(cv2.matchTemplate(ref,t['near'].astype(np.float32),cv2.TM_CCORR),0,None)/count
        score=2*precision*recall/(precision+recall+1e-9)
        raw=(t['alpha']>80).astype(np.float32);inside=cv2.matchTemplate(gm,raw,cv2.TM_CCORR)/max(1,raw.sum())
        bx,by,ex,ey=t['bbox'];guess=round(cx-(bx+ex-1)/2)+PAD
        low=max(0,guess-12);high=min(w-(pw-2*PAD),guess+12)
        if low>high:continue
        xs=np.arange(low,high+1);ix=xs-PAD-x0
        valid=(ix>=0)&(ix<score.shape[1]);xs=xs[valid];ix=ix[valid]
        for shift in shifts:
            for row in range(max(0,(int(yy.min())+shift)//rh-2),min(p['text_lines']-max(r['row'] for r in t['rows']),(int(yy.max())+shift)//rh+2)):
                iy=row*rh-PAD-shift-y0
                if not 0<=iy<score.shape[0] or not len(ix):continue
                vals=np.where(inside[iy,ix]>=.88,score[iy,ix],-1);evaluated+=len(ix)
                # Retain two nearby positions so representable spacing can win.
                for k in np.argsort(vals)[-2:]:
                    val=float(vals[k])
                    if val>=p['template_min_fit']*.8:out[shift].append(dict(fit=val,row=int(row),x=int(xs[k]),template=t,shift=int(shift)))
    for shift in shifts:out[shift].sort(key=lambda q:-q['fit'])
    return out,evaluated

def anchors_for(pipe,q):
    bychar={g['char']:i for i,g in enumerate(pipe.glyphs) if len(g['char'])==1};result={}
    for row in q['template']['rows']:
        x=q['x']+row['x'];pl=[]
        for c in row['text']:
            if c not in bychar:return None
            idx=bychar[c];pl.append((idx,x));x+=pipe.glyphs[idx]['width']
        result[q['row']+row['row']]=pl
    return result

def merge_anchors(pipe,existing,new):
    merged={r:list(pl) for r,pl in existing.items()}
    for r,pl in new.items():
        merged.setdefault(r,[]);merged[r].extend(pl);merged[r].sort(key=lambda v:v[1])
        end=0;prev=''
        for idx,x in merged[r]:
            c=pipe.glyphs[idx]['char'];gap=exact_gap(pipe,end,x,prev,c)
            if gap is None:return None
            end=x+pipe.glyphs[idx]['width'];prev=c
    return merged

def local_free_fit(pipe,binary,roi,shift,p):
    """Scout only ROI rows with free glyphs before reserving a whole feature.

    This does not generate or freeze the surrounding AA. It provides a cheap
    rejection baseline for inputs already accurately represented by free glyphs.
    """
    from sjis_refined_pipeline import render_text
    def move(a):
        b=np.zeros_like(a)
        if shift==0:return a.copy()
        if 0<shift<len(a):b[shift:]=a[:-shift]
        elif -len(a)<shift<0:b[:shift]=a[-shift:]
        return b
    target=move(np.where(roi,binary,0));mask=move(roi);yy,xx=np.where(mask)
    if not len(xx):return 0.
    h,w=binary.shape;rh=pipe.row_height;cap=min(w,int(xx.max())+19);lines=['']*p['text_lines']
    saved={k:getattr(pipe,k,None) for k in ['_anchor_rows','_active_row','_row_orientation','_row_eye_zones','_axis_rows','_row_recommendation']}
    try:
        pipe._anchor_rows={};pipe._row_orientation=None;pipe._row_eye_zones=None;pipe._axis_rows=None;pipe._row_recommendation={}
        for r in range(max(0,(int(yy.min())-3)//rh),min(p['text_lines'],(int(yy.max())+3)//rh+1)):
            if pipe._cancel():raise InterruptedError()
            pipe._active_row=r;stripe=target[r*rh:(r+1)*rh,:cap];m=mask[r*rh:(r+1)*rh,:cap]
            scores=pipe._scores(stripe,np.zeros_like(stripe,np.float32),m,[],p)
            lines[r],_=pipe._place(scores,stripe,m,dict(p,p_method='Web-safe DP',bg_mode='0',tone_weight=0))
        im=render_text('\n'.join(lines),pipe.font,h,w,rh);sk=skeleton(255-im.min(2))
        guard=cv2.dilate(np.uint8(mask),np.ones((7,7),np.uint8))>0
        from feature_templates import f1
        return float(f1(sk&guard,(target>0)&mask))
    finally:
        for k,v in saved.items():setattr(pipe,k,v)

def plan(pipe,binary,eye,mouth,p,base_shift=0):
    start=time.perf_counter();bank,active=bank_for(pipe,p);rh=pipe.row_height;regions=[]
    shifts=list(range(base_shift-p['eye_y_search'],base_shift+p['eye_y_search']+1))
    for kind,mask in [('eye',eye),('mouth',mouth)]:
        n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(mask),8)
        for label in range(1,n):
            roi=labels==label;target=(binary>0)&roi;templates,info=candidates(pipe,active,target,kind,p)
            ranked,evaluated=scan(pipe,templates,target,roi,shifts,p)
            regions.append(dict(kind=kind,roi=roi,target=target,box=stats[label,:4].tolist(),ranked=ranked,info=info,evaluated=evaluated))
    # Shared phase for all eyes keeps relative heights, face and body coherent.
    voting=[r for r in regions if r['kind']=='eye' and r['target'].sum()>=3]
    shift_scores={}
    profile=(binary>0).sum(1);h=len(binary)
    for s in shifts:
        fits=[r['ranked'][s][0]['fit'] if r['ranked'][s] else 0. for r in voting]
        dest=np.arange(h)+s;lost=float(profile[(dest<0)|(dest>=h)].sum())/max(1,float(profile.sum()))
        shift_scores[s]=float(np.mean(fits))-.002*abs(s-base_shift)-lost if fits else -abs(s-base_shift)
    chosen=max(shifts,key=lambda s:(shift_scores[s],-abs(s-base_shift))) if voting else base_shift
    anchors={};records=[]
    for region in regions:
        target=region['target'];roi=region['roi'];margin=p['template_margin'];guard=cv2.dilate(np.uint8(roi),np.ones((2*margin+1,2*margin+1),np.uint8))>0
        item=dict(kind=region['kind'],roi=region['box'],roi_coordinate_system='unshifted AA canvas',status='fallback',candidate_information=region['info'],scored_positions=region['evaluated'],reason='최소 일치도 또는 폭·위치 조건을 충족하는 후보 없음')
        choices=[];seen=set()
        scout=None
        if p['feature_adoption']=='국소 매칭과 비교' and region['ranked'][chosen]:
            scout=local_free_fit(pipe,binary,roi,chosen,p)
            if chosen!=base_shift:scout=max(scout,local_free_fit(pipe,binary,roi,base_shift,p))
            item['local_free_fit']=scout
        for q in region['ranked'][chosen]:
            if pipe._cancel():raise InterruptedError()
            key=(q['template']['record']['id'],q['row'])
            if key in seen:continue
            seen.add(key);q=dict(q);edits=[]
            if p['feature_mode']=='템플릿 + 문자 조정':
                pp,edits,fit=adapt(pipe,q['template'],q['x']-PAD,q['row']*rh-PAD-chosen,target,near(target),guard,p)
                q['template']=pp;q['fit']=fit
            if q['fit']<p['template_min_fit']:continue
            sk=q['template']['sk'];px=q['x']-PAD;py=q['row']*rh-PAD-chosen
            # ROI-local padded metrics include ALL target ink, not just the patch.
            im=np.zeros_like(target);a=max(0,px);b=max(0,py);c=min(im.shape[1],px+sk.shape[1]);d=min(im.shape[0],py+sk.shape[0])
            if c>a and d>b:im[b:d,a:c]=sk[b-py:d-py,a-px:c-px]
            yy,xx=np.where(guard);box=(slice(max(0,int(yy.min())-2),min(h,int(yy.max())+3)),slice(max(0,int(xx.min())-2),min(im.shape[1],int(xx.max())+3)))
            metrics=measure(im[box],target[box]);score=objective(metrics) if p['feature_multimetric'] else metrics['f1']
            # Small prior favors an intact, sourced form in near ties.
            score+=p['template_strength']*.1*(q['template']['record'].get('origin')!='combination')
            choices.append((score,q,edits,metrics))
            if len(choices)>=8:break
        for score,q,edits,metrics in sorted(choices,key=lambda v:-v[0]):
            if scout is not None and metrics['f1']+p['template_strength']<scout+.005:
                item['reason']='국소 일반 문자 매칭이 더 좋아 템플릿 예약 생략';continue
            aa=anchors_for(pipe,q)
            if aa is None:continue
            merged=merge_anchors(pipe,anchors,aa)
            if merged is None:continue
            anchors=merged;rec=q['template']['record']
            item.update(status='applied',reason='눈·입을 먼저 고정하고 주변을 다시 매칭',template_id=rec['id'],template_rows=q['template']['rows'],
                        row_start=q['row'],x_start=q['x'],fit=metrics['f1'],metrics=metrics,objective=float(score),edits=edits,origin=rec.get('origin','huku'),
                        style=rec.get('style'),lower_family=rec.get('lower_family'),row_roles=rec.get('row_roles'),part_sources=rec.get('part_sources',[]),sources=rec.get('sources',[]));break
        records.append(item)
    if not anchors:chosen=base_shift
    return chosen,anchors,records,dict(sha256=bank.digest,eligible_templates=len(active),seconds=time.perf_counter()-start,
                                      phase_scores=shift_scores,base_shift=base_shift,selected_shift=chosen,
                                      phase_rule='shared global target translation; fixed text baseline; relative eye height preserved',
                                      filter_rule='measured size, upper stroke angle, lower ink centroid; no learned gaze/expression classifier')

def reserved_place(pipe,scores,stripe,roi,p,anchors):
    """Constrained DP cannot cross or overwrite a reserved complete character."""
    from placement_modes import candidates,legal,next_state
    w,n=scores.shape;opts=candidates(pipe,scores,p);forced=dict((x,i) for i,x in anchors)
    occupied=np.zeros(w,bool);last=0
    for i,x in anchors:occupied[x:x+pipe.glyphs[i]['width']]=True;last=max(last,x+pipe.glyphs[i]['width'])
    dp=np.full((w+1,3),-1e12);dp[0,0]=0;back={}
    for x in range(w):
        if x%64==0 and pipe._cancel():raise InterruptedError()
        ids=[forced[x]] if x in forced else ([] if occupied[x] else opts[x])
        for i in ids:
            g=pipe.glyphs[i];end=x+g['width'];token=g['char']
            if end>w or (x not in forced and occupied[x:end].any()):continue
            for state in range(3):
                if dp[x,state]<-1e11 or not legal(token,x,state):continue
                ns=next_state(token);val=dp[x,state]+float(scores[x,i])-(p['dot_penalty'] if state==2 and token.startswith('.') else 0.)
                if val>dp[end,ns]:dp[end,ns]=val;back[end,ns]=(x,state,i)
    tail=np.r_[np.cumsum((stripe/255.).sum(0)[::-1])[::-1],0];final=dp-p['missing_w']*tail[:,None];final[:last]=-1e12
    if not p['bg_mode'].startswith('0') and p['tone_weight']>0:final[:max(0,w-p['x_tolerance'])]=-1e12
    x,st=np.unravel_index(np.argmax(final),final.shape)
    if final[x,st]<-1e11:raise ValueError('예약한 눈 문자열을 CP932 공백 규칙에 맞게 배치할 수 없습니다.')
    out=[]
    while x:px,ps,i=back[x,st];out.append((i,px));x,st=px,ps
    out.reverse()
    while out and not pipe.glyphs[out[-1][0]]['char'].strip() and out[-1][1]>=last:out.pop()
    return ''.join(pipe.glyphs[i]['char'] for i,x in out),out
