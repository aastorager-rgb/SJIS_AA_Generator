"""0.2.8: fixed-baseline, web-safe proportional text synthesis.

Independent implementation of measured-width DP; Orinrin source was read
for behavior, not copied. All placements are realizable serialized text.
"""
from pathlib import Path
import hashlib
import json
import math
import threading
import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from font_coverage import supported_codepoints
from palette_roles import normalize,PURE_H,PURE_V

FONT_SIZE, ROW_HEIGHT = 16, 18
ROOT = Path(__file__).resolve().parent
DEFAULT_PALETTE = ROOT / 'refined_palette.json'
CUSTOM_DEFAULT="．，‘’“”¨･…：；ﾟ°｡。~`！∫λ〝?"
DOT_DEFAULT=".,，:’;¨･・…'‘’“”；ﾞﾟ．′xｘXＸ_｡。~`"



def thin_image(binary, method='Zhang-Suen'):
    from thinning_algorithms import dispatch
    return dispatch(binary,method,_zhang_suen)

def _zhang_suen(binary):
    # Zhang-Suen's two parallel deletion subiterations, implemented with array operations.
    a=np.pad(np.uint8(binary>0),1)
    while True:
        changed=False
        for step in (0,1):
            p=[a[:-2,1:-1],a[:-2,2:],a[1:-1,2:],a[2:,2:],a[2:,1:-1],a[2:,:-2],a[1:-1,:-2],a[:-2,:-2]]
            count=sum(p);trans=sum((p[i]==0)&(p[(i+1)%8]==1) for i in range(8))
            if step==0:prod1=p[0]*p[2]*p[4];prod2=p[2]*p[4]*p[6]
            else:prod1=p[0]*p[2]*p[6];prod2=p[0]*p[4]*p[6]
            remove=(a[1:-1,1:-1]>0)&(count>=2)&(count<=6)&(trans==1)&(prod1==0)&(prod2==0)
            if remove.any():a[1:-1,1:-1][remove]=0;changed=True
        if not changed:break
    return a[1:-1,1:-1]*255


def orientation(image,window=5):
    a = image.astype(np.float32)
    if a.max(initial=0) > 1: a /= 255.
    a = cv2.GaussianBlur(a, (3, 3), .7)
    gx = cv2.Scharr(a, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(a, cv2.CV_32F, 0, 1)
    xx = cv2.boxFilter(gx*gx, -1, (window, window))
    yy = cv2.boxFilter(gy*gy, -1, (window, window))
    xy = cv2.boxFilter(gx*gy, -1, (window, window))
    theta = .5 * np.arctan2(2*xy, xx-yy) + np.pi/2
    confidence = np.sqrt((xx-yy)**2 + 4*xy**2) / (xx+yy+1e-6)
    return np.cos(2*theta)*confidence, np.sin(2*theta)*confidence, confidence


def read_rgb(path):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert('RGBA')
        bg = Image.new('RGBA', im.size, 'white')
        return np.asarray(Image.alpha_composite(bg, im).convert('RGB')).copy()


def render_text(text, font, height=None, width=None, row_height=18):
    lines = text.split('\n')
    getw = lambda c: max(1, int(round(font.getlength(c))))
    widths = [sum(getw(c) for c in line) for line in lines]
    out = Image.new('RGB', (max(1, width or max(widths, default=1)), height or len(lines)*row_height), 'white')
    d = ImageDraw.Draw(out)
    for r, line in enumerate(lines):
        x = 0
        for c in line:
            d.text((x, r*row_height), c, font=font, fill='black')
            x += getw(c)
    return np.asarray(out)


def validate_text(text, encoding='cp932'):
    text.encode(encoding, errors='strict')
    if '\t' in text or '  ' in text: raise ValueError('연속 반각 공백/탭은 허용되지 않습니다.')
    if any(s.startswith(' ') for s in text.split('\n')): raise ValueError('행 첫 반각 공백은 허용되지 않습니다.')


def defaults():
    from settings import default_parameters
    return default_parameters()


class SJISPipeline:
    def _stage(self,name,total=None):
        if getattr(self,'_work',None):self._work.begin(name,total)
    def _tick(self,count):
        if getattr(self,'_work',None):self._work.tick(count)
    def __init__(self):
        self.font_size=16;self.row_height=18
        self._device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if self._device.type == 'cpu': torch.set_num_threads(min(4, torch.get_num_threads()))
        self._cache_key = None
        self._lock = threading.RLock()
        self.last_metadata = {}
        self.last_placements = []
        self._cancel = lambda: False
        self._last_binary = None

    def configure(self, params):
        size=int(params.get('font_size',16));height=int(params.get('row_height',size+2))
        if size not in (12,16) or height!=size+2:
            raise ValueError('지원 글자 크기는 12px/14px 행, 16px/18px 행입니다.')
        self.font_size=size;self.row_height=height

    def extract_lines(self, rgb, text_lines, method, threshold, line_thickness, kmeans_k, invert_output):
        from line_preprocessing import METHODS,extract
        if method in METHODS:
            binary,self.preprocess_metadata=extract(rgb,int(text_lines)*self.row_height,method,threshold,line_thickness,thin_image)
            self._last_binary=binary.copy()
            return binary if invert_output else 255-binary
        self.preprocess_metadata=dict(selected_method=method,legacy=True)
        h = int(text_lines)*self.row_height
        w = max(1, round(h*rgb.shape[1]/rgb.shape[0]))
        a = cv2.resize(rgb, (w,h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
        smooth = cv2.bilateralFilter(gray, 5, 30, 30)
        if method == 'Direct Line Art':
            binary = np.uint8(gray < threshold)*255
        elif method in ['Photo Contours','Photo Details']:
            if method=='Photo Details':gray=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(gray)
            smooth = cv2.bilateralFilter(gray, 9, 65, 65)
            # Upscaling a small photograph dilutes gradients. Scale the threshold too.
            edge_threshold=threshold/max(1.,h/rgb.shape[0])
            binary = cv2.Canny(smooth, max(3,edge_threshold/3), max(6,edge_threshold), L2gradient=True)
        elif method == 'Flow-guided DoG':
            # Smooth the unoriented tangent field, then integrate DoG along curved flow.
            f = smooth.astype(np.float32)/255.
            co, si, _ = orientation(f)
            for _ in range(3):
                co = cv2.GaussianBlur(co,(5,5),1.)
                si = cv2.GaussianBlur(si,(5,5),1.)
                norm = np.sqrt(co*co+si*si)+1e-6; co/=norm; si/=norm
            angle = .5*np.arctan2(si,co); tx=np.cos(angle);ty=np.sin(angle)
            yy,xx=np.mgrid[:h,:w].astype(np.float32)
            sigma=max(.6,line_thickness*.5)
            dog=np.zeros_like(f)
            for off in range(-4,5):
                sample=cv2.remap(f,xx-off*ty,yy+off*tx,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
                weight=math.exp(-off*off/(2*sigma*sigma))/sigma-.98*math.exp(-off*off/(2*(sigma*1.6)**2))/(sigma*1.6)
                dog+=sample*weight
            acc=dog.copy();total=1.
            for sign in [-1,1]:
                px,py=xx.copy(),yy.copy();vx,vy=tx*sign,ty*sign
                for step in range(1,5):
                    px+=vx;py+=vy
                    nx=cv2.remap(tx,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
                    ny=cv2.remap(ty,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
                    flip=np.where(nx*vx+ny*vy<0,-1.,1.).astype(np.float32)
                    vx,vy=nx*flip,ny*flip
                    wt=math.exp(-step*step/8.)
                    acc+=wt*cv2.remap(dog,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT);total+=wt
            binary=np.uint8(acc/total < (threshold-127)/255.*.10)*255
        elif method.startswith('Segmentation'):
            cv2.setRNGSeed(42)
            lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB).reshape(-1,3).astype(np.float32)
            _,labels,_=cv2.kmeans(lab,int(kmeans_k),None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,20,.5),3,cv2.KMEANS_PP_CENTERS)
            labels=labels.reshape(h,w); b=np.zeros((h,w),bool)
            b[1:]|=labels[1:]!=labels[:-1];b[:,1:]|=labels[:,1:]!=labels[:,:-1];binary=b.astype(np.uint8)*255
        elif method.startswith('XDoG'):
            sigma=max(.5,line_thickness*.5);f=smooth.astype(np.float32)
            dog=cv2.GaussianBlur(f,(0,0),sigma)-.98*cv2.GaussianBlur(f,(0,0),sigma*2)
            binary=np.uint8(dog < threshold/255.*10-5)*255
        elif method.startswith('Canny'):
            binary=cv2.Canny(smooth,threshold//2,threshold,L2gradient=True)
        elif method.startswith('Adaptive'):
            binary=cv2.adaptiveThreshold(smooth,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,15,(threshold-127)/5.+5)
        elif method.startswith('Laplacian') or method.startswith('Sobel'):
            f=cv2.GaussianBlur(smooth,(0,0),max(.5,line_thickness*.5))
            if method.startswith('Laplacian'): edge=np.abs(cv2.Laplacian(f,cv2.CV_32F,ksize=3))
            else: edge=cv2.magnitude(cv2.Sobel(f,cv2.CV_32F,1,0),cv2.Sobel(f,cv2.CV_32F,0,1))
            binary=np.uint8(edge>threshold)*255
        else: binary=np.uint8(smooth<threshold)*255
        self._last_binary=binary.copy()
        return binary if invert_output else 255-binary

    def process_thinning(self,binary_img,clean_strength,method):
        # Contract: nonzero is foreground; never infer polarity from global brightness.
        b=np.uint8(binary_img>127)*255
        if 'None' in method:return b
        sk=thin_image(b,method)
        if clean_strength>0:
            n,labels,stats,_=cv2.connectedComponentsWithStats(sk,8)
            keep=np.ones(n,np.uint8);keep[0]=0
            # Keep long skinny strokes; remove only short isolated components.
            for i in range(1,n):
                if stats[i,4]<max(2,round(clean_strength*6)) and max(stats[i,2:4])<max(3,round(clean_strength*4)):keep[i]=0
            sk=keep[labels]*255
        return sk

    def load_resources(self,char_list_path,font_path,char_tone_path,params=None):
        p=defaults();p.update(params or {});self.configure(p)
        paths=[Path(char_list_path),Path(font_path),Path(p['palette_path']),Path(p['corpus_path']),Path(p['template_path']),ROOT/'eye_character_sets.json',ROOT/'models/eye_regional_palette.json']
        key=(tuple((str(f.resolve()),f.stat().st_mtime_ns if f.exists() else 0) for f in paths),p['encoding'],p['macros'],self.font_size,self.row_height,p['thin_method'],p['frequency_source'],p['corpus_context_w']>0,p['eye_style'])
        if self._cache_key==key:return self.glyphs,self.font
        self.font=ImageFont.truetype(font_path,self.font_size)
        palette=json.loads(paths[2].read_text(encoding='utf-8')) if paths[2].exists() else {}
        from huku_prior import HukuPrior
        from eye_regions import character_regions,NAMES
        eye_palette=json.loads((ROOT/'eye_character_sets.json').read_text(encoding='utf-8'))
        region_roles=character_regions(palette if any(k in palette for k in NAMES) else eye_palette)
        from palette_assemblies import character_roles9,selected,row_roles
        assemblies=json.loads(paths[4].read_text(encoding='utf-8')).get('templates',[]) if paths[4].exists() else []
        roles9=character_roles9(assemblies,self.font,p['eye_style'])
        # Retain the user's original role sets; the new annotations add the
        # previously absent middle and lower-center roles, including real people.
        for c,zs in region_roles.items():
            for z in zs:roles9.setdefault(c,set()).update({0:[0],1:[1],2:[2],3:[6,7],4:[7,8]}[z])
        palette=dict(palette)
        from tone_mapping import PALETTE
        palette['tone']=PALETTE
        regional=json.loads(paths[6].read_text(encoding='utf-8')) if paths[6].exists() else {}
        for c,zs in regional.get('supplied_palette_roles',{}).items():roles9.setdefault(c,set()).update(zs)
        for item in regional.get('compounds',[]):
            if p['eye_style']=='실재 인물형':continue
            palette.setdefault('eye_regional_compound',[]).append(item['text'])
            for c in item['text']:roles9.setdefault(c,set()).update(item['regions'])
        for t in assemblies:
            if t['kind']!='eye' or not selected(t,p['eye_style']):continue
            for row,role in zip(t['rows'],row_roles(t)):
                palette.setdefault('eye_observed_'+role,[]).append(row['text'])
        self.huku=HukuPrior(paths[3]) if paths[3].exists() else None
        if self.huku is None and (p['frequency_source']=='HukuTemp latest' or p['corpus_context_w']>0):
            raise FileNotFoundError('Huku 추천 자료가 없습니다. 자료를 선택하거나 Huku 추천을 0으로 설정하세요.')
        if self.huku is not None and p['corpus_context_w']>0:
            palette=dict(palette);eye_motifs=self.huku.data.get('eye_motifs',[])
            palette['corpus_motif']=[t for t in self.huku.data.get('motifs',[]) if t not in eye_motifs]
            palette['eye_motif']=eye_motifs
        freqs={}
        raw=Path(char_list_path).read_bytes()
        try:txt=raw.decode('utf-8-sig')
        except UnicodeError:txt=raw.decode('cp932')
        skipped=[]
        has_frequency='frequency' in txt.splitlines()[0].lower()
        for line in txt.splitlines()[1:]:
            try:
                if has_frequency:body,freq=line.rsplit(',',1)
                else:body,freq=line,1
                c=body.split(',',1)[1] if ',' in body else body
                if c.startswith('"') and c.endswith('"') and len(c)>1:c=c[1:-1]
                if c=='""':c='"'
                if len(c)!=1:skipped.append(c);continue
                freqs[c]=max(freqs.get(c,0),float(freq))
            except (ValueError,IndexError):skipped.append(line[:30])
        roles,token_set=normalize(palette,p['macros']);tokens={c:1 for c in token_set}
        # Tone periods remain atomic even when eye/line phrase matching is off.
        tokens.update({c:1 for c in PALETTE})
        for token in token_set:
            for c in token:freqs.setdefault(c,1)
        for c in '　 .!ilｉｌ|/\\／＼-‐－―─￣_＿一':freqs.setdefault(c,1)
        # A style filter must not silently make other templates unloadable.
        for t in assemblies:
            for row in t['rows']:
                for c in row['text']:freqs.setdefault(c,1)
        tokens.update({c:1 for c in freqs})
        maxf=max(freqs.values(),default=1);self.glyphs=[]
        cmap=supported_codepoints(font_path)
        self._stage('문자 렌더링',len(tokens))
        for token_index,token in enumerate(sorted(tokens,key=lambda c:(len(c),c))):
            if token_index%64==0:
                if self._cancel():raise InterruptedError()
                self._tick(token_index)
            if not token or '  ' in token or token.startswith(' ') and token!=' ':continue
            try:token.encode(p['encoding'])
            except UnicodeError:skipped.append(token);continue
            if cmap is not None and any(ord(c) not in cmap for c in token):skipped.append(token);continue
            widths=[max(1,int(round(self.font.getlength(c)))) for c in token];w=sum(widths)
            if w>112:continue
            # Include overhanging ink (e.g. italic f) in the excess-ink cost.
            pad=self.font_size;im=Image.new('L',(w+2*pad,self.row_height+2*pad));d=ImageDraw.Draw(im);x=0
            for c,cw in zip(token,widths):d.text((x+pad,pad),c,font=self.font,fill=255);x+=cw
            all_coverage=np.asarray(im).astype(np.float32)/255.
            coverage=all_coverage[pad:pad+self.row_height,pad:pad+w].copy()
            binary=np.uint8(coverage>=.35)*255
            if token.strip() and not binary.any():skipped.append(token);continue
            sk=thin_image(binary,p['thin_method']).astype(np.float32)/255.
            padded=np.pad(sk,8)
            co,si,conf=orientation(padded)
            co,si,conf=co[8:-8,8:-8],si[8:-8,8:-8],conf[8:-8,8:-8]
            # Ports are glyph pixels near top/bottom, retaining slope of actual stroke.
            ports=[]
            for region in [sk[:6],sk[-6:]]:
                yy,xx=np.where(region>0);ports.append(float(np.mean(xx)) if xx.size else None)
            ys,xs=np.where(sk>0)
            slope=float(np.polyfit(ys,xs,1)[0]) if len(set(ys))>4 else 0.
            dist=cv2.distanceTransform(np.uint8(sk==0),cv2.DIST_L2,3) if sk.any() else np.full_like(sk,5.)
            prox=np.maximum(0,1-dist/2.)
            zones=set().union(*(region_roles.get(c,set()) for c in token))
            if not zones:
                if 'eye_upper' in roles.get(token,set()):zones.update([0,1,2])
                if 'eye_lower' in roles.get(token,set()):zones.update([3,4])
            zones9=set().union(*(roles9.get(c,set()) for c in token))
            from hand_structure import branch_cost
            self.glyphs.append(dict(char=token,width=w,mask=sk,coverage=coverage,prox=prox,eye_regions=sorted(zones),eye_regions9=sorted(zones9),hand_branch_cost=branch_cost(sk),
                                    co=co*sk,si=si*sk,ink=float(sk.sum()),roles=roles.get(token,set()),
                                    freq=float(np.mean([self.huku.frequency(c) if p['frequency_source']=='HukuTemp latest' else np.log1p(freqs.get(c,1))/np.log1p(maxf) for c in token])),
                                    rendered_ink=float(all_coverage.sum()),
                                    overhang_ink=float(all_coverage.sum()-coverage.sum()),
                                    excess_ink=float(np.maximum(coverage-sk,0).sum()),
                                    stroke_ratio=float(all_coverage.sum()/max(1,sk.sum())),
                                    ports=ports,slope=slope))
        self._stage('매칭 자료 준비');self.groups={}
        for i,g in enumerate(self.glyphs):self.groups.setdefault(g['width'],[]).append(i)
        self.weights={}
        self.coverage_weights={}
        for w,ids in self.groups.items():
            gs=[self.glyphs[i] for i in ids]
            self.weights[w]=torch.tensor(np.stack([[g['mask'],g['co'],g['si'],g['prox']] for g in gs]),device=self._device)
            self.coverage_weights[w]=torch.tensor(np.stack([g['coverage'] for g in gs])[:,None],device=self._device)
        self._fw_width=round(self.font.getlength('　'));self._hw_width=round(self.font.getlength(' '));self._dot_width=round(self.font.getlength('.'))
        self.resource_report=dict(glyphs=len(self.glyphs),macros=sum(len(g['char'])>1 for g in self.glyphs),skipped=len(skipped),skipped_examples=skipped[:20])
        self._cache_key=key
        return self.glyphs,self.font

    def _scores(self,stripe,tone,roi,prev,p):
        from scoring_batch import score_batch,shift
        tol=int(p['y_tolerance']);offsets=[0]+[dy for dy in range(-tol,tol+1) if dy]
        batches=score_batch(self,np.stack([shift(stripe,dy) for dy in offsets]),np.stack([shift(tone,dy) for dy in offsets]),roi,prev,p,offsets)
        base=batches[0].copy();batches-=np.array([abs(dy)*p['y_shift_penalty'] for dy in offsets],np.float32)[:,None,None]
        index=np.argmax(batches,axis=0);best=np.take_along_axis(batches,index[None],axis=0)[0];choices=np.asarray(offsets,np.int8)[index]
        maps=getattr(self,'_axis_rows',None)
        for i,g in enumerate(self.glyphs):
            cw=g['width'];count=len(stripe[0])-cw+1
            if not g['char'].strip():best[:,i]=base[:,i];choices[:,i]=0
            # A snapped straight span has already spent the shared Y budget.
            elif p['mesh_enabled'] and p['straight_w']>0 and maps is not None and count>0:
                occupied=((maps[0]>0)|(maps[1]>0)).any(0)
                active=np.convolve(occupied,np.ones(cw),mode='valid')>0
                loc=np.flatnonzero(active);best[loc,i]=base[loc,i];choices[loc,i]=0
        self._score_ychoice=choices
        return best

    def _refine_neighbours(self,base_scores,placements,binary,roi,p):
        rows=len(placements);rh=self.row_height
        self._stage('아랫줄 연결 재검토',min(2,int(p['context_passes']))*(rows-1));done=0
        for _ in range(min(2,int(p['context_passes']))):
            for r in range(rows-2,-1,-1):
                self._active_row=r
                scores=base_scores[r].copy();stripe=binary[r*rh:(r+1)*rh]
                below=np.zeros(binary.shape[1],np.float32)
                for idx,x in placements[r+1]:
                    g=self.glyphs[idx];port=g['ports'][0]
                    if port is not None:below+=np.maximum(0,1-np.abs(np.arange(len(below))-x-port)/3.)
                support=(stripe[-4:]>0).any(0)
                hand=getattr(self,'last_layers',{}).get('hand_mask')
                hand_support=np.zeros_like(support) if hand is None or hand.shape!=binary.shape else (hand[r*rh:(r+1)*rh]>0).any(0)
                for idx,g in enumerate(self.glyphs):
                    port=g['ports'][1]
                    if port is None:continue
                    count=binary.shape[1]-g['width']+1
                    if count<=0:continue
                    x=np.arange(count)+port;ix=np.clip(x.astype(int),0,len(below)-1)
                    scores[:count,idx]+=.3*(p['connect_w']+p['hand_connect_w']*hand_support[ix])*np.interp(x,np.arange(len(below)),below)*support[ix]
                _,placements[r]=self._place(scores,stripe,roi[r*rh:(r+1)*rh],p)
                done+=1;self._tick(done)
        return placements

    def _place(self,scores,stripe,roi,p):
        anchors=getattr(self,'_anchor_rows',{}).get(getattr(self,'_active_row',-1),[])
        if anchors:
            from eye_first import reserved_place
            return reserved_place(self,scores,stripe,roi,p,anchors)
        if p['p_method']=='Sequential':
            from placement_modes import sequential
            return sequential(self,scores,stripe,roi,p)
        if p['p_method']=='Score-Priority':
            from placement_modes import score_priority
            return score_priority(self,scores,stripe,roi,p)
        if p['p_method']!='Web-safe DP':raise ValueError('지원되지 않는 배치 방식: '+p['p_method'])
        w,n=scores.shape;k=min(p['top_k'],n)
        top=np.argpartition(scores,-k,axis=1)[:,-k:]
        # Always offer gap symbols and 3/4px vertical alternatives, regardless of top-K.
        special=[i for i,g in enumerate(self.glyphs) if g['char'] in set([' ','　','.','!','i','l','ｉ','ｌ','|'])|PURE_H|PURE_V]
        # State 0=other, 1=half-space, 2=dot: repeated adjustment dots cost extra.
        dp=np.full((w+1,3),-1e12,np.float64);dp[0,0]=0
        back={}
        col=(np.float32(stripe)/255.).sum(0);suffix=np.r_[np.cumsum(col[::-1])[::-1],0]
        for x in range(w):
            if x%64==0 and self._cancel():raise InterruptedError()
            candidates=np.unique(np.r_[top[x],special])
            for state in range(3):
                if dp[x,state]<-1e11:continue
                for idx in candidates:
                    g=self.glyphs[idx];token=g['char'];cw=g['width'];end=x+cw
                    if end>w:continue
                    half=token==' '
                    if half and (state==1 or x==0):continue
                    nextstate=1 if token.endswith(' ') else (2 if token.endswith('.') else 0)
                    val=dp[x,state]+float(scores[x,idx])
                    if state==2 and token.startswith('.'):val-=p['dot_penalty']
                    if val>dp[end,nextstate]:dp[end,nextstate]=val;back[end,nextstate]=(x,state,int(idx))
        # Trailing white space is unnecessary; ending early still pays missing-ink cost.
        final=dp-p['missing_w']*suffix[:,None]
        if not p['bg_mode'].startswith('0') and p['tone_weight']>0:
            final[:max(0,w-p['x_tolerance'])]=-1e12
        x,state=np.unravel_index(np.argmax(final),final.shape);tokens=[]
        while x:
            px,ps,idx=back[x,state];tokens.append((idx,px));x,state=px,ps
        tokens.reverse()
        if not (p['bg_mode'].startswith('2') and p['tone_weight']>0):
            while tokens and not self.glyphs[tokens[-1][0]]['char'].strip():tokens.pop()
        line=''.join(self.glyphs[i]['char'] for i,x in tokens)
        return line,tokens

    def _fill_tone(self,placements,binary,tone,roi,p,protected=None):
        """Only replace whitespace spans; never replace structural dots or eye pixels."""
        if not p['bg_mode'].startswith('2') or p['tone_weight']<=0:return placements
        from tone_mapping import allowed,cost as tone_cost,period_cost
        plan=getattr(self,'_region_plan',None)
        choices=[i for i,g in enumerate(self.glyphs) if allowed(g,p)]
        result=[];j=0
        if protected is None:protected=cv2.dilate(np.uint8((binary>0)|roi),np.ones((5,5),np.uint8))
        while j<len(placements):
            idx,x=placements[j];g=self.glyphs[idx]
            if g['char'].strip():result.append((idx,x));j+=1;continue
            end=x+g['width'];k=j+1
            while k<len(placements) and not self.glyphs[placements[k][0]]['char'].strip():
                end=placements[k][1]+self.glyphs[placements[k][0]]['width'];k+=1
            tone_prefix=np.r_[0,np.cumsum(tone.mean(0))];protected_prefix=np.r_[0,np.cumsum(protected.any(0))]
            width=end-x;dp={(0,False):(0.,[])}
            for pos in range(width):
                for prevhalf in (False,True):
                    if (pos,prevhalf) not in dp:continue
                    cost,path=dp[pos,prevhalf]
                    for ci in choices:
                        cg=self.glyphs[ci];cw=cg['width'];half=cg['char'].endswith(' ')
                        if pos+cw>width or cg['char'].startswith(' ') and (prevhalf or x+pos==0):continue
                        blocked=protected_prefix[x+pos+cw]!=protected_prefix[x+pos]
                        if cg['char'].strip() and blocked:continue
                        local=0. if blocked else float((tone_prefix[x+pos+cw]-tone_prefix[x+pos])/cw)
                        if plan is not None and not blocked:
                            local=float(plan[2][self._active_row,x+pos+cw//2])
                        value=cost+tone_cost(cg,local,p)
                        if plan is not None and not blocked:
                            value+=period_cost(self,plan,self._active_row,x+pos,ci,p)
                        key=(pos+cw,half)
                        if key not in dp or value<dp[key][0]:dp[key]=(value,path+[(ci,x+pos)])
            found=[v for (pos,state),v in dp.items() if pos==width]
            result.extend(min(found,key=lambda v:v[0])[1] if found else placements[j:k]);j=k
        return result

    def generate(self,ori_rgb,thinned_bin,mask_bin,params,progress_callback,log_callback,cancel_check=None):
        with self._lock:
            from settings import normalize_params
            p=normalize_params(params);self._cancel=cancel_check or (lambda:False)
            self.configure(p)
            try:return self._generate(ori_rgb,thinned_bin,mask_bin,p,progress_callback,log_callback)
            except InterruptedError:return None,None,None
            finally:self._cancel=lambda:False

    def _generate(self,rgb,thinned,mask,p,progress,log):
        self._row_hand=None;self._row_hand_bridges=None
        self._stage('문자 자료 읽기')
        log('리소스 검사 및 실제 폭 팔레트 구성...')
        self.load_resources(p['char_csv'],p['font_path'],p['char_tone'],p)
        h=int(p['text_lines'])*self.row_height;w=max(1,round(h*thinned.shape[1]/thinned.shape[0]))
        binary=cv2.resize(thinned,(w,h),interpolation=cv2.INTER_NEAREST)
        painted=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST) if p['use_roi'] and mask is not None else np.zeros((h,w),np.uint8)
        if painted.max(initial=0)<=1:painted=painted*255
        roi=painted>=240
        mouth_roi=(painted>=192)&(painted<240)
        hand_roi=painted==96
        jaw_hint=painted==160
        manual_mesh=(painted>=128)&(painted<192)&~jaw_hint
        manual_detail=(painted>0)&(painted<96)
        # Restore small ROI strokes removed by component cleanup, but retain chosen thinning.
        protected_mask=roi|mouth_roi|manual_mesh|hand_roi
        if p['mask_restore_small'] and protected_mask.any() and self._last_binary is not None:
            original=cv2.resize(self._last_binary,(w,h),interpolation=cv2.INTER_NEAREST)
            restored=self.process_thinning(original,0,p['thin_method']);binary[protected_mask]=restored[protected_mask]
        tone=(255-cv2.cvtColor(cv2.resize(rgb,(w,h)),cv2.COLOR_RGB2GRAY)).astype(np.float32)/255.
        from tone_mapping import map_tone
        tone=map_tone(tone,p);self._stage('부위 선화와 윤곽 준비')
        shift=int(p['global_y_shift'])
        if p['auto_phase']:
            # Rank global phases by line loss in font row gaps; ROI has higher importance.
            profile=(binary>0).sum(1)+3*((binary>0)&(roi|mouth_roi)).sum(1)
            costs=[]
            for off in range(-8,10):
                dest=np.arange(h)+off;lost=(dest<0)|(dest>=h)|((dest%self.row_height)>=self.font_size)
                costs.append((float(profile[lost].sum())+.02*abs(off),off))
            shift=min(costs)[1]
        from feature_preprocessing import restore_details,collapse_groove_loops
        binary,detail_evidence,detail_records=restore_details(rgb,binary,painted,getattr(self,'_detail_mask',None),p,
                         lambda a:self.process_thinning(a,0,p['thin_method']),self._cancel)
        groove_count=0
        if p['groove_cleanup']:
            binary,groove_count=collapse_groove_loops(binary,rgb,roi|mouth_roi,lambda a:self.process_thinning(a,0,p['thin_method']))
        from hand_structure import connect as connect_hand
        binary,hand_bridges,hand_records=connect_hand(binary,hand_roi,self.row_height,p,self._cancel)
        self._anchor_rows={};early_records=[];early_library=None
        early=p['use_roi'] and p['feature_mode']!='끄기' and p['template_stage']=='눈 우선 배치' and (roi|mouth_roi).any()
        frame={};aligned_rgb=rgb
        frame_plan=None
        if early and p['eye_frame']:
            from eye_frame import choose,warp_lines,apply
            matrix,frame=choose(self,binary,roi,mouth_roi,p,shift)
            if matrix is not None:
                from eye_first import plan
                trial=warp_lines(binary,matrix)
                trial_roi,trial_mouth=apply(matrix,(roi,mouth_roi))
                candidate=plan(self,trial,trial_roi,trial_mouth,dict(p,eye_y_search=0),frame['phase'])
                applied=[t for t in candidate[2] if t['kind']=='eye' and t['status']=='applied']
                if len(applied)==2:
                    binary,roi,mouth_roi,frame_plan=trial,trial_roi,trial_mouth,candidate
                    jaw_hint,=apply(matrix,(jaw_hint,))
                    (manual_mesh,manual_detail,hand_roi,hand_bridges,detail_evidence,tone,aligned_rgb)=apply(
                        matrix,(manual_mesh,manual_detail,hand_roi,hand_bridges,detail_evidence,tone,cv2.resize(rgb,(w,h))))
                    frame['matrix']=matrix.tolist()
                else:
                    frame.update(scale=1.,angle=0.,reason='양눈을 모두 예약하지 못해 원래 구도 유지')
                    frame.pop('phase',None)
        if early:
            self._stage('눈·입 후보와 Y 위치 탐색')
            log('눈·입 원형/부위 후보와 전체 Y 정렬을 먼저 선택...')
            from eye_first import plan
            shift,self._anchor_rows,early_records,early_library=frame_plan or plan(self,binary,roi,mouth_roi,p,shift)
        def move(a):
            b=np.zeros_like(a)
            if shift==0:return a
            if 0<shift<h:b[shift:]=a[:-shift]
            elif -h<shift<0:b[:shift]=a[-shift:]
            return b
        binary,roi,tone=move(binary),move(roi),move(tone)
        manual_mesh,manual_detail,mouth_roi=move(manual_mesh),move(manual_detail),move(mouth_roi)
        hand_roi,hand_bridges=move(hand_roi),move(hand_bridges)
        if p['simplify']>0:
            n,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
            for i in range(1,n):
                component=labels==i
                if stats[i,4]<p['simplify'] and not (roi|manual_mesh)[component].any():binary[component]=0
        original_target=binary.copy()
        self._axis_rows=None;axis_h=np.zeros_like(binary);axis_v=axis_h.copy();axis_records=[];mesh_layers={};mesh_meta={}
        if p['mesh_enabled']:
            from perceptual_structure import scaffold,axis_guides
            shifted_rgb=move(cv2.resize(aligned_rgb,(w,h)))
            binary,mesh_layers,mesh_meta=scaffold(binary,shifted_rgb,roi|mouth_roi|hand_roi,manual_mesh,manual_detail,self.row_height,p)
            levels=sorted({int(np.argmax(g['coverage'].sum(1))) for g in self.glyphs if all(c in PURE_H for c in g['char']) and g['ink']>0})
            binary,axis_h,axis_v,axis_records=axis_guides(binary,roi|mouth_roi|hand_roi,self.row_height,levels,p)
        from structure_layers import separate
        structure,details,tone_layer,protected=separate(binary,aligned_rgb,roi|mouth_roi|hand_roi,self.row_height)
        self.last_layers=dict(structure=structure,details=details,tone=tone_layer,protected=protected)
        if p['layer_separation']:
            tone=move(map_tone(tone_layer,p))
        self.last_layers['tone']=tone.copy()
        self.last_layers.update(mesh_layers)
        self.last_layers['feature_detail']=move(detail_evidence)
        self.last_layers.update(hand_mask=np.uint8(hand_roi)*255,hand_bridges=hand_bridges)
        self.last_layers.update(original=original_target,axis_horizontal=axis_h,axis_vertical=axis_v,eye_mask=np.uint8(roi)*255,mouth_mask=np.uint8(mouth_roi)*255,mesh_mask=np.uint8(manual_mesh)*255)
        oc,os,_=orientation(binary,window=15)
        from eye_regions import region_masks
        eye_zones=region_masks(roi,p['eye_region_layout'],self.row_height) if p['eye_spatial'] else None
        recommender=None
        if p['recommendation_w']>0:
            from recommendation import Recommender
            path=Path(p['recommendation_path'])
            if not path.exists():raise FileNotFoundError('문자 추천 모델이 없습니다. 영상 추천 모델 파일을 선택하거나 이미지 기반 문자 추천을 0으로 설정하세요.')
            if getattr(self,'_recommender_path',None)!=(str(path),path.stat().st_mtime_ns):
                self._recommender=Recommender(path);self._recommender_path=(str(path),path.stat().st_mtime_ns)
            recommender=self._recommender
        lines=[];placements=[];prev=[];row_scores=[];y_choices=[]

        self._stage('문자 매칭',p['text_lines'])
        for r in range(p['text_lines']):
            self._active_row=r
            if self._cancel():raise InterruptedError()
            y=r*self.row_height;stripe=binary[y:y+self.row_height]
            self._row_orientation=(oc[y:y+self.row_height],os[y:y+self.row_height])
            self._row_eye_zones=None if eye_zones is None else eye_zones[:,y:y+self.row_height]
            self._row_hand=hand_roi[y:y+self.row_height];self._row_hand_bridges=hand_bridges[y:y+self.row_height]
            self._axis_rows=(axis_h[y:y+self.row_height],axis_v[y:y+self.row_height])
            self._row_recommendation={}
            if recommender is not None:
                probs=recommender.predict(binary,y,self.font_size,self.row_height)
                self._row_recommendation={c:probs[:,i] for i,c in enumerate(recommender.chars)}
            scores=self._scores(stripe,tone[y:y+self.row_height],roi[y:y+self.row_height],prev,p)
            row_scores.append(scores);y_choices.append(self._score_ychoice)
            line,pl=self._place(scores,stripe,roi[y:y+self.row_height],p)
            line=''.join(self.glyphs[i]['char'] for i,x in pl)
            lines.append(line);placements.append(pl)
            prev=[(self.glyphs[i],x) for i,x in pl if self.glyphs[i]['ink']>0]
            progress(round((r+1)/p['text_lines']*95))
            self._tick(r+1)
        if self.huku is not None and p['corpus_context_w']>0:
            self._stage('문자 문맥 재검토',len(placements))
            for r,row in enumerate(placements):
                self._active_row=r
                endchars={x+self.glyphs[i]['width']:self.glyphs[i]['char'][-1] for i,x in row}
                adjusted=row_scores[r].copy()
                for x,left in endchars.items():
                    if x>=w or left.isspace():continue
                    for i,g in enumerate(self.glyphs):
                        if not g['char'].strip() or x+g['width']>w or adjusted[x,i]<=-1e6:continue
                        evidence=(binary[r*self.row_height:(r+1)*self.row_height,x:x+g['width']]>0)&(g['mask']>0)
                        if evidence.any():adjusted[x,i]+=p['corpus_context_w']*self.huku.pair(left,g['char'][0])
                row_scores[r]=adjusted
                _,placements[r]=self._place(adjusted,binary[r*self.row_height:(r+1)*self.row_height],roi[r*self.row_height:(r+1)*self.row_height],p)
                self._tick(r+1)
        if p['context_passes']>0:
            placements=self._refine_neighbours(row_scores,placements,binary,roi,p)
        from path_match import improve,audit
        previous=placements.copy()
        placements,path_review,route_map=improve(self,binary,roi|mouth_roi,roi,row_scores,placements,p)
        self.last_layers['route_map']=route_map
        from horizontal_spacing import adjust
        self._stage('가로 간격 보정',len(placements));horizontal=[]
        compare=bool(path_review and p['path_review'])
        reference_changes=[];changes_by_row=[]
        for r,row in enumerate(placements):
            span=slice(r*self.row_height,(r+1)*self.row_height)
            args=(binary[span],roi[span]|mouth_roi[span],p,row_scores[r],self._anchor_rows.get(r,[]))
            placements[r],changes=adjust(self,row,*args)
            changes_by_row.append(changes)
            if compare and previous[r]!=row:
                previous[r],original_changes=adjust(self,previous[r],*args)
            else:previous[r],original_changes=placements[r],changes
            reference_changes.append(original_changes)
            self._tick(r+1)
        if compare:
            self._stage('공백 보정 후 연결 검수')
            restored=audit(self,binary,previous,placements,path_review,roi|mouth_roi)
            for r in restored:changes_by_row[r]=reference_changes[r]
        horizontal=[dict(change,row=r) for r,items in enumerate(changes_by_row) for change in items]
        from part_match import recompose
        self._stage('눈·손가락·얼굴 윤곽 재구성')
        part_review,part_layers=recompose(self,binary,move(cv2.resize(aligned_rgb,(w,h))),
            roi,mouth_roi,hand_roi,move(jaw_hint),manual_mesh,manual_detail,placements,row_scores,p)
        self.last_layers.update(part_layers)
        changed={s['row'] for s in part_review['spans']}
        if changed:
            horizontal=[v for v in horizontal if not any(s['row']==v['row'] and s['x']<=v['x']<s['end'] for s in part_review['spans'])]
            protected[part_layers['part_main']]=255
        # Tone filling runs after structural refinement so the reverse pass cannot erase it.
        # Reserved whitespace in a multirow template is part of its shape too.
        for r,anchors in self._anchor_rows.items():
            for i,x in anchors:protected[r*self.row_height:(r+1)*self.row_height,x:x+self.glyphs[i]['width']]=255
        self._region_plan=None
        if p['region_tone'] and p['bg_mode'].startswith('2') and p['tone_weight']>0:
            from tone_mapping import region_plan
            self._region_plan=region_plan(self,tone,protected,p)
        self._stage('명암 채우기',len(placements))
        filled=[]
        for r,row in enumerate(placements):
            if self._cancel():raise InterruptedError()
            self._active_row=r
            filled.append(self._fill_tone(row,binary[r*self.row_height:(r+1)*self.row_height],
                    tone[r*self.row_height:(r+1)*self.row_height],roi[r*self.row_height:(r+1)*self.row_height],p,
                    protected[r*self.row_height:(r+1)*self.row_height]));self._tick(r+1)
        placements=filled;self._stage('원형 보정 및 결과 렌더링')
        lines=[''.join(self.glyphs[i]['char'] for i,x in row) for row in placements]
        text='\n'.join(lines);validate_text(text,p['encoding'])
        self.last_before_templates=render_text(text,self.font,height=h,width=w,row_height=self.row_height)
        from feature_templates import refine
        if early:template_matches,template_library=early_records,early_library
        else:text,template_matches,template_library=refine(self,text,binary,roi,mouth_roi,p,self._cancel)
        template_changed_rows=set()
        if not early and any(m['status']=='applied' for m in template_matches):
            # All final characters belong to the existing palette. Rebuild actual
            # placements so the saved grid and offsets refer to the final text.
            by_char={g['char']:i for i,g in enumerate(self.glyphs) if len(g['char'])==1};before_placements=placements;placements=[]
            for r,line in enumerate(text.split('\n')):
                if line==lines[r]:placements.append(before_placements[r]);continue
                template_changed_rows.add(r)
                x=0;row=[]
                for c in line:
                    idx=by_char[c];row.append((idx,x));x+=self.glyphs[idx]['width']
                placements.append(row)
        validate_text(text,p['encoding'])
        out=render_text(text,self.font,height=h,width=w,row_height=self.row_height)
        grid=cv2.cvtColor(255-binary,cv2.COLOR_GRAY2RGB)
        for r,pl in enumerate(placements):
            for idx,x in pl:cv2.rectangle(grid,(x,r*self.row_height),(x+self.glyphs[idx]['width']-1,(r+1)*self.row_height-1),(170,200,255),1)
        self.last_placements=placements
        self.last_target=binary.copy()
        from feature_metrics import measure
        from feature_templates import skeleton
        final_sk=skeleton(255-out.min(2));feature_evaluation=[]
        for kind,m in [('eye',roi),('mouth',mouth_roi)]:
            n,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(m),8)
            for label in range(1,n):
                x,y,bw,bh=stats[label,:4];pad=p['template_margin'];ys=slice(max(0,y-pad),min(h,y+bh+pad));xs=slice(max(0,x-pad),min(w,x+bw+pad))
                region=labels==label
                feature_evaluation.append(dict(kind=kind,roi=[int(x),int(y),int(bw),int(bh)],metrics=measure(final_sk[ys,xs],((binary>0)&region)[ys,xs])))
        self.last_metadata=dict(version='0.2.8',revision='r1',parameters=p,selected_y_shift=shift,path_review=path_review,eye_frame=frame,part_review=part_review,
                                tone_regions=0 if self._region_plan is None else self._region_plan[3],
                                hand_connections=hand_records,horizontal_adjustments=horizontal,horizontal_error_limit=p['x_tolerance'],
                                feature_templates=template_matches,feature_template_library=template_library,
                                feature_evaluation=feature_evaluation,feature_detail_preprocessing=detail_records,groove_loops_collapsed=groove_count,
                                reserved_rows=sorted(self._anchor_rows),reserved_glyphs={str(r):[(self.glyphs[i]['char'],int(x)) for i,x in pl] for r,pl in self._anchor_rows.items()},
                                before_templates_note='눈 우선 배치에서는 같은 결과; 0.2.2 비교는 같은 입력으로 별도 생성' if early else '완성 후 보정 이전 결과',
                                resource_report=self.resource_report,canvas=[w,h],
                                scaffold=mesh_meta,axis_adjustments=axis_records,
                                vertical_tolerance=p['y_tolerance'],matching_y_offsets=[[None if r in template_changed_rows or (i,x) in self._anchor_rows.get(r,[]) or (r in changed and any(s['row']==r and s['x']<=x<s['end'] for s in part_review['spans'])) else int(y_choices[r][x,i]) for i,x in row] for r,row in enumerate(placements)],
                                template_changed_rows=sorted(template_changed_rows),
                                corpus_model=self.huku.data.get('provenance') if self.huku is not None else None,
                                eye_palette_count=sum(any('eye' in r for r in g['roles']) for g in self.glyphs),
                                preprocessing=getattr(self,'preprocess_metadata',{}),
                                font_size=self.font_size,row_height=self.row_height,
                                typography={c:float(self.font.getlength(c)) for c in ['　',' ','.','!','i','l']},
                                placement=p['p_method']+'; exact measured-width text; no consecutive half spaces',
                                recommendation_sha256=recommender.digest if recommender else None,
                                input_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        progress(100);log('완료: CP932/공백 규칙 검증 및 최종 문자열 재렌더링')
        return text,grid,out
