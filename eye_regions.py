"""0.1.7.5's five eye regions, confined to each connected painted eye."""
import numpy as np,cv2
NAMES=['eyes_up_left','eyes_up_center','eyes_up_right','eyes_low_left','eyes_low_right']
NAMES9=['eyes_'+v+'_'+s for v in ['up','mid','low'] for s in ['left','center','right']]
def character_regions(palette):
    result={}
    for i,name in enumerate(NAMES):
        values=palette.get(name,[]);values=[values] if isinstance(values,str) else values
        for token in values:
            for c in token:
                if not c.isspace():result.setdefault(c,set()).add(i)
    return result
def region_masks(roi,layout='기존 5구역',row_height=18):
    extended=layout=='크기별 3단계'
    labels_count,labels,stats,_=cv2.connectedComponentsWithStats(np.uint8(roi),8);out=np.zeros((9 if extended else 5,*roi.shape),np.float32)
    for label in range(1,labels_count):
        x,y,w,h,area=stats[label];yy,xx=np.mgrid[:h,:w];inside=labels[y:y+h,x:x+w]==label;upper=yy<h/2
        tests=[upper&(xx<w*.3),upper&(xx>=w*.3)&(xx<w*.7),upper&(xx>=w*.7),~upper&(xx<w*.5),~upper&(xx>=w*.5)]
        if extended:
            bands=[yy<h/3,(yy>=h/3)&(yy<h*2/3),yy>=h*2/3] if h>row_height*2 else [upper,np.zeros_like(upper),~upper]
            columns=[xx<w*.3,(xx>=w*.3)&(xx<w*.7),xx>=w*.7]
            tests=[band&col for band in bands for col in columns]
        for i,test in enumerate(tests):out[i,y:y+h,x:x+w]=np.maximum(out[i,y:y+h,x:x+w],inside&test)
    return out
