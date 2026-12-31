"""Evaluate all allowed vertical offsets together; no repeated per-glyph Python loop."""
import numpy as np,cv2,torch
from sjis_refined_pipeline import orientation,DOT_DEFAULT
from palette_roles import PURE_H,PURE_V
def shift(a,dy):
    out=np.zeros_like(a)
    if dy>0:out[:-dy]=a[dy:]
    elif dy<0:out[-dy:]=a[:dy]
    else:return a
    return out
def score_batch(self,stripes,tones,roi,prev,p,offsets):
    batch,h,w=stripes.shape;binary=np.float32(stripes)/255.
    maps=[orientation(im) for im in binary];co,si,conf=[np.stack([m[i] for m in maps]) for i in range(3)]
    if p['context_w']>0 and getattr(self,'_row_orientation',None) is not None:
        cc,ss=self._row_orientation;cc=np.stack([shift(cc,dy) for dy in offsets]);ss=np.stack([shift(ss,dy) for dy in offsets]);weight=min(1.,p['context_w'])
        co=(1-weight)*co+weight*cc;si=(1-weight)*si+weight*ss
    # Width evidence is independent of the glyph identity and frequency.
    # This is a thin-line style prior: a skeleton cannot recover lost source width.
    expected=np.stack([cv2.GaussianBlur(im,(3,3),.45) for im in binary])
    expected=np.maximum(expected,binary)
    expected_t=torch.tensor(expected[:,None],device=self._device)
    dist=np.stack([cv2.distanceTransform(np.uint8(im==0),cv2.DIST_L2,3) if im.any() else np.full_like(im,20) for im in binary])
    prox=np.maximum(0,1-dist/2.)
    feats=np.stack([prox,co*binary,si*binary,binary],axis=1)
    t=torch.tensor(feats,device=self._device)
    scores=np.full((batch,w,len(self.glyphs)),-1e8,np.float32)
    # The previous row is invariant across glyph candidates. Build its connection
    # field once instead of scanning every previous glyph for every candidate.
    field_x=np.arange(w*8,dtype=np.float32)/8
    connection=np.zeros_like(field_x)
    if p['connect_w']>0 or p['hand_connect_w']>0:
        for old,ox in prev:
            if old['ports'][1] is None:continue
            expected=ox+old['ports'][1]+np.clip(old['slope'],-2,2)*6
            connection+=np.maximum(0,1-np.abs(field_x-expected)/3.)
    crossing=np.max(binary[:,:4],axis=1)
    for cw,ids in self.groups.items():
        if self._cancel():raise InterruptedError()
        if cw>w:continue
        kernels=self.weights[cw]
        # One grouped convolution computes proximity, direction and input coverage.
        with torch.no_grad():
            n=len(ids)
            k=kernels.permute(1,0,2,3).reshape(4*n,1,h,cw)
            val=torch.nn.functional.conv2d(t,k,groups=4).reshape(batch,4,n,-1).permute(1,0,2,3).cpu().numpy()
        with torch.no_grad():
            actual_overlap=torch.nn.functional.conv2d(expected_t,self.coverage_weights[cw]).squeeze(2).cpu().numpy()
            # Painted ink support, not mask area divided by a wide glyph box.
            rt=torch.tensor(roi.astype(np.float32)[None,None],device=self._device)
            eye_overlap=torch.nn.functional.conv2d(rt,kernels[:,0:1]).squeeze(0).squeeze(1).cpu().numpy()
            zones=getattr(self,'_row_eye_zones',None)
            zone_overlap=None
            if p['eye_spatial'] and zones is not None and zones.any():
                zone_tensor=torch.tensor(zones[:,None],device=self._device)
                zone_overlap=torch.nn.functional.conv2d(zone_tensor,kernels[:,0:1]).squeeze(2).cpu().numpy()
        ov,dc,ds,covered=val
        total=np.stack([np.convolve(row,np.ones(cw),mode='valid') for row in binary.sum(1)])
        rsum=np.convolve(roi.sum(0),np.ones(cw),mode='valid')/(cw*h)
        rw=np.minimum(1,rsum*3)
        hand=getattr(self,'_row_hand',None)
        hand_fraction=np.convolve(hand.sum(0),np.ones(cw),mode='valid')/(cw*h) if hand is not None and hand.shape==roi.shape else np.zeros_like(rsum)
        relaxation=p['hand_shape_relax']*np.minimum(1,hand_fraction*3) if p['hand_connect_w']>0 else 0.
        den=p['density_w']+(p['roi_den_w']-p['density_w'])*rw
        pha=p['phase_w']+(p['roi_pha_w']-p['phase_w'])*rw
        missing=p['missing_w']+(p['roi_mis_w']-p['missing_w'])*rw
        freq_weight=p['freq_w']+(p['roi_frq_w']-p['freq_w'])*rw
        if p['bg_mode'].startswith('1') and p['tone_weight']>0:
            tone_average=np.stack([np.convolve(row,np.ones(cw)/cw,mode='valid') for row in tones.mean(1)])
        for j,idx in enumerate(ids):
            g=self.glyphs[idx];ink=g['ink']
            # Shape reward relative to leaving the same interval blank.
            extra=np.maximum(0,ink-ov[:,j]);miss=np.maximum(0,total-covered[:,j])
            phase=np.maximum(0,(covered[:,j]-(dc[:,j]+ds[:,j]))*.5-total*.08)
            s=ov[:,j]-den*(1-relaxation)*extra-pha*(1-relaxation)*phase-missing*miss
            s-=p['distance_w']*extra
            s+=freq_weight*g['freq']*(ov[:,j]>0)
            s-=.16*len(g['char'])
            # Actual alpha coverage catches thick brackets/dots hidden by skeletonization.
            off_ink=np.maximum(0,g['rendered_ink']-actual_overlap[:,j])
            s-=p['ink_w']*off_ink
            s-=p['width_w']*max(0,g['stroke_ratio']-1.35)*ov[:,j]
            s-=p['hand_connect_w']*hand_fraction*g['hand_branch_cost']*.5
            # Weak per-character prior complements the existing log-frequency reward.
            s-=p['prior_w']*(1-g['freq'])*len(g['char'])*(ov[:,j]>0)
            if g['char'].strip():
                s=np.where(ov[:,j]>0,s,-3.-ink*p['density_w']-missing*total)
                if g['roles']:s+=p['palette_weight']*ov[:,j]/max(1,ink)
                if self.huku is not None and len(g['char'])>1:
                    s+=p['corpus_context_w']*self.huku.internal(g['char'])*np.minimum(1,ov[:,j]/max(1,ink))
                if any('eye' in r for r in g['roles']):
                    support_ink=eye_overlap[j]
                    glyph_zones=g.get('eye_regions9',[]) if zone_overlap is not None and len(zone_overlap)==9 else g['eye_regions']
                    if zone_overlap is not None and glyph_zones:
                        # Disjoint regions count each ink pixel only once.
                        support_ink=np.minimum(support_ink,zone_overlap[glyph_zones,j].sum(0))
                    support=np.minimum(1,support_ink/max(1,ink))
                    fit=np.minimum(1,ov[:,j]/max(1,ink))
                    specificity=.2 if all(c in PURE_H|PURE_V|set('.,:;') for c in g['char']) else 1.
                    # Respect the user's full slider range. A blank mask gives
                    # exactly zero boost, even when an eye glyph is adjacent.
                    s+=max(0,p['eye_char_w'])*support*fit*specificity*min(1,cw/self.font_size)
                    if len(g['char'])>1:s=np.where(eye_overlap[j]>0,s,-1e8)
                # Match bottom/top stroke coordinates, not equality of character names.
                top=g['ports'][0]
                if top is not None and (p['connect_w']>0 or p['hand_connect_w']>0):
                    xs=np.arange(s.shape[-1])+top
                    closeness=np.interp(xs,field_x,connection)
                    support=crossing[:,np.clip(xs.astype(int),0,w-1)]
                    s+=p['connect_w']*closeness*support*(ov[:,j]/max(1,ink))
                    s+=p['hand_connect_w']*hand_fraction*closeness*support*(ov[:,j]/max(1,ink))
                s-=p['dot_penalty']*sum(c in DOT_DEFAULT for c in g['char'])
                s-=p['custom_penalty']*sum(c in p['custom_chars'] for c in g['char'])
                if all(c in '‥・･' for c in g['char']):s-=8.*(ov[:,j]/max(1,ink)<.45)*(rsum==0)
            else:s=-missing*total-.005
            # Recommendation is bounded and cannot make a no-overlap glyph attractive.
            learned=getattr(self,'_row_recommendation',{})
            if len(g['char'])==1 and g['char'] in learned:
                s+=p['recommendation_w']*np.minimum(2.,learned[g['char']][:s.shape[-1]]*10)*(ov[:,j]>0)
            if p['mesh_enabled'] and g['char'].strip():
                maps=getattr(self,'_axis_rows',None)
                if maps is not None:
                    for axis,field,allowed in [('h',maps[0],PURE_H),('v',maps[1],PURE_V)]:
                        mass=np.convolve((field>0).sum(0),np.ones(cw),mode='valid')
                        # Only isolated straight spans dominate a candidate.
                        fraction=np.minimum(1,mass/(np.maximum(1,total)))
                        fraction*= (rsum==0)
                        if not all(c in allowed for c in g['char']):s-=p['straight_w']*fraction*max(2,ink)
                fit=np.minimum(1,ov[:,j]/max(1,ink))
                s-=p['omission_w']*(1-fit)*(rsum==0)
            from tone_mapping import PALETTE
            if len(g['char'])>1 and g['char'] in PALETTE and not (g['roles']-{'tone'}):s=np.full_like(s,-1e8)
            if p['bg_mode'].startswith('1') and p['tone_weight']>0:
                from tone_mapping import allowed,cost
                gain=40*cw*tone_average**2-cost(g,tone_average,p) if allowed(g,p) else -1e8
                s=np.where((total==0)&(rsum==0)&(hand_fraction==0),gain,s)
            scores[:,:s.shape[-1],idx]=s
    return scores
