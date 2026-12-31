"""Type-specific stroke/edge extraction. Foreground is 255; no generic edge merging."""
import cv2
import numpy as np

METHODS=['Auto (type-aware)','Ink Centerline','Soft AA Centerline','Illustration Hybrid','Dark Stroke + Color Boundary','Photo Structure','Photo Detail 018','Semantic Photo 1','Semantic Photo 2']

def classify(rgb):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    saturation=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)[:,:,1]
    bright=float(np.mean(gray>205));mono=float(np.mean(saturation<25))
    # A suggestion, not a semantic image classifier. Manual mode is always available.
    if mono>.92 and bright>.58:return 'Soft AA Centerline' if np.percentile(gray,10)>125 else 'Ink Centerline'
    if bright>.56:return 'Soft AA Centerline'
    return 'Photo Structure'

def hysteresis(response,high,low_ratio=.45):
    weak=np.uint8(response>high*low_ratio)
    n,labels=cv2.connectedComponents(weak,8)
    keep=np.zeros(n,np.uint8);keep[np.unique(labels[response>high])]=1;keep[0]=0
    return keep[labels]*255

def dark_ridges(gray,scale,threshold):
    """Positive normal curvature of dark strokes with subpixel ridge localization."""
    f=cv2.GaussianBlur(gray.astype(np.float32),(0,0),max(.65,scale))
    gx=cv2.Sobel(f,cv2.CV_32F,1,0,ksize=3)/8
    gy=cv2.Sobel(f,cv2.CV_32F,0,1,ksize=3)/8
    xx=cv2.Sobel(f,cv2.CV_32F,2,0,ksize=3)/4
    yy=cv2.Sobel(f,cv2.CV_32F,0,2,ksize=3)/4
    xy=cv2.Sobel(f,cv2.CV_32F,1,1,ksize=3)/4
    delta=np.sqrt((xx-yy)**2+4*xy**2)
    lam=(xx+yy+delta)*.5;other=(xx+yy-delta)*.5
    theta=.5*np.arctan2(2*xy,xx-yy);nx=np.cos(theta);ny=np.sin(theta)
    offset=-(gx*nx+gy*ny)/(lam+1e-6)
    # The center must fall inside this pixel, not on either flank of a wide line.
    localized=(np.abs(offset*nx)<=.5)&(np.abs(offset*ny)<=.5)&(lam>0)
    response=np.maximum(0,lam-np.abs(other)*.25)*localized
    return hysteresis(response,max(.4,threshold/40))

def extract(rgb,height,method,threshold,scale,thin):
    width=max(1,round(height*rgb.shape[1]/rgb.shape[0]))
    a=cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA if height<rgb.shape[0] else cv2.INTER_CUBIC)
    gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    selected=classify(a) if method==METHODS[0] else method
    scale=max(.4,float(scale))
    photo_meta={}
    if selected=='Dark Stroke + Color Boundary':
        # A dark ribbon has two edges. Keep the ribbon, suppress nearby chroma edges.
        zoom=cv2.resize(rgb,(2*width,2*height),interpolation=cv2.INTER_CUBIC)
        lab=cv2.cvtColor(cv2.GaussianBlur(zoom,(0,0),max(.65,scale)),cv2.COLOR_RGB2LAB)
        k=max(7,round(scale*13)|1)
        black=cv2.morphologyEx(lab[:,:,0],cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        ribbon=hysteresis(black,max(6,threshold*.32),.48)
        cover=cv2.dilate(ribbon,np.ones((7,7),np.uint8))
        edge=np.zeros_like(ribbon)
        for channel in cv2.split(lab):
            edge|=cv2.Canny(channel,max(6,threshold*.32),max(12,threshold*.86),L2gradient=True)
        edge[cover>0]=0
        binary=np.uint8(cv2.resize(ribbon|edge,(width,height),interpolation=cv2.INTER_AREA)>48)*255
        photo_meta=dict(stroke_pixels=int(np.count_nonzero(ribbon)),color_edge_pixels=int(np.count_nonzero(edge)))
    elif selected.startswith('Semantic Photo'):
        from photo_semantic import infer
        style=int(selected[-1])
        # Infer a filled drawing first; do not run Canny on its stroke boundaries.
        drawing=np.full_like(gray,255) if np.ptp(rgb)==0 else cv2.resize(infer(rgb,style),(width,height),interpolation=cv2.INTER_AREA)
        binary=hysteresis(255-drawing,max(5,255-float(threshold)),.65)
        photo_meta=dict(model_style=style,model='Chan et al. Informative Drawings',inference='local CPU',max_side=640)
    elif selected in ['Ink Centerline','Soft AA Centerline']:
        # Detect the filled dark stroke, not its two intensity boundaries.
        if selected=='Soft AA Centerline':
            binary=dark_ridges(gray,scale,threshold)
        else:
            # Local adaptive filled-stroke extraction tolerates uneven paper brightness.
            size=max(7,round(15*scale)|1)
            binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,size,max(2,threshold/20))
    else:
        smooth=cv2.bilateralFilter(gray,7,40,5)
        if selected=='Photo Detail 018':smooth=cv2.createCLAHE(clipLimit=1.6,tileGridSize=(8,8)).apply(smooth)
        smooth=cv2.GaussianBlur(smooth,(0,0),max(.45,scale*.75))
        gx=cv2.Sobel(smooth,cv2.CV_32F,1,0);gy=cv2.Sobel(smooth,cv2.CV_32F,0,1)
        mag=cv2.magnitude(gx,gy);positive=mag[mag>3]
        quantile=np.clip(.45+float(threshold)/510,.5,.95)
        minimum=threshold/max(1,height/rgb.shape[0])
        high=max(12,minimum,float(np.quantile(positive,quantile))) if positive.size else max(12,minimum)
        edges=cv2.Canny(smooth,high*.4,high,L2gradient=True)
        # Narrow dark ridges have two Canny boundaries. Replace those boundaries
        # only where a locally supported dark stroke exists; never close all edges.
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
        response=cv2.morphologyEx(smooth,cv2.MORPH_BLACKHAT,k)
        ink=hysteresis(response,max(8,high*.16))
        dist=cv2.distanceTransform(ink,cv2.DIST_L2,3)
        skeleton=thin(ink)
        xx=cv2.GaussianBlur(gx*gx,(0,0),2);yy=cv2.GaussianBlur(gy*gy,(0,0),2);xy=cv2.GaussianBlur(gx*gy,(0,0),2)
        coherence=np.sqrt((xx-yy)**2+4*xy**2)/(xx+yy+1e-6)
        ridge=(skeleton>0)&(dist>=1.35)&(dist<=3.5)&(coherence>.55)
        n,lab,stats,_=cv2.connectedComponentsWithStats(np.uint8(ridge),8)
        keep=np.zeros(n,np.uint8)
        for i in range(1,n):
            if stats[i,4]>=4:keep[i]=1
        ridge=keep[lab]*255
        region=cv2.dilate(ridge,np.ones((7,7),np.uint8))>0
        # Preserve isolated low-contrast contours outside the dark-ridge region.
        binary=edges.copy();binary[region]=0;binary=np.maximum(binary,ridge)
        if selected=='Illustration Hybrid':
            # Add thin drawn strokes which are under the wide-ridge cutoff.
            fine=thin(hysteresis(response,max(10,high*.20)))
            binary=np.maximum(binary,np.where(region,fine,0).astype(np.uint8))
    meta=dict(requested_method=method,selected_method=selected,threshold=float(threshold),scale=scale,
              foreground_fraction=float((binary>0).mean()),note='Complexity is diagnostic, not semantic quality.',**photo_meta)
    return binary,meta

def quality(skeleton):
    b=np.uint8(skeleton>0);n,lab,stats,_=cv2.connectedComponentsWithStats(b,8)
    neighbours=cv2.filter2D(b,cv2.CV_16S,np.ones((3,3),np.int16))-b
    pixels=int(b.sum())
    return dict(skeleton_density=float(b.mean()),components=n-1,
                tiny_pixels_fraction=float(sum(s[4] for s in stats[1:] if s[4]<5)/max(1,pixels)),
                endpoints_per_1000=1000*float(((neighbours==1)&(b>0)).sum())/max(1,pixels))
