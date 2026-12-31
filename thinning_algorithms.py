"""Explicit implementations. K3M uses Saeed et al. 2010 section 3 tables."""
import numpy as np
import cv2

A0={3,6,7,12,14,15,24,28,30,31,48,56,60,62,63,96,112,120,124,126,127,129,131,135,143,159,191,192,193,195,199,207,223,224,225,227,231,239,240,241,243,247,248,249,251,252,253,254}
A1={7,14,28,56,112,131,193,224}
A2={7,14,15,28,30,56,60,112,120,131,135,193,195,224,225,240}
A3={7,14,15,28,30,31,56,60,62,112,120,124,131,135,143,193,195,199,224,225,227,240,241,248}
A4={7,14,15,28,30,31,56,60,62,63,112,120,124,126,131,135,143,159,193,195,199,207,224,225,227,231,240,241,243,248,249,252}
A5={7,14,15,28,30,31,56,60,62,63,112,120,124,126,131,135,143,159,191,193,195,199,207,224,225,227,231,239,240,241,243,248,249,251,252,254}
OFF=[(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]

def guo_hall(binary):
    a=np.pad(np.uint8(binary>0),1)
    while True:
        changed=False
        for iteration in (0,1):
            p2,p3,p4,p5,p6,p7,p8,p9=[a[1+dy:a.shape[0]-1+dy,1+dx:a.shape[1]-1+dx] for dy,dx in OFF]
            c=((1-p2)&(p3|p4))+((1-p4)&(p5|p6))+((1-p6)&(p7|p8))+((1-p8)&(p9|p2))
            n=np.minimum((p9|p2)+(p3|p4)+(p5|p6)+(p7|p8),(p2|p3)+(p4|p5)+(p6|p7)+(p8|p9))
            m=((p6|p7|(1-p9))&p8) if iteration==0 else ((p2|p3|(1-p5))&p4)
            remove=(a[1:-1,1:-1]>0)&(c==1)&(n>=2)&(n<=3)&(m==0)
            if remove.any():a[1:-1,1:-1][remove]=0;changed=True
        if not changed:return a[1:-1,1:-1]*255

def k3m(binary):
    a=np.pad(np.uint8(binary>0),1);lut=np.zeros(256,bool);lut[list(A0)]=True
    def weight(y,x):return sum(int(a[y+dy,x+dx])*(1<<i) for i,(dy,dx) in enumerate(OFF))
    while True:
        values=sum(a[1+dy:a.shape[0]-1+dy,1+dx:a.shape[1]-1+dx].astype(np.uint16)*(1<<i) for i,(dy,dx) in enumerate(OFF))
        ys,xs=np.where((a[1:-1,1:-1]>0)&lut[values]);border=list(zip(ys+1,xs+1));changed=False
        for table in (A1,A2,A3,A4,A5):
            # Sequential deletion is essential; parallel deletion changes this algorithm.
            for y,x in border:
                if a[y,x] and weight(y,x) in table:a[y,x]=0;changed=True
        if not changed:break
    # One sequential A1pix pass, as specified after the iterative portion.
    for y,x in zip(*np.where(a)):
        if weight(y,x) in A0:a[y,x]=0
    return a[1:-1,1:-1]*255

def dispatch(binary,method,zhang):
    if method=='Guo-hall':return guo_hall(binary)
    if method=='K3M':return k3m(binary)
    if method=='Zhang-Suen':return zhang(binary)
    if method.startswith('None'):return np.uint8(binary>0)*255
    raise ValueError(f'지원되지 않는 세선화: {method}. KMM/KNN/K3N으로 다른 알고리즘을 대신 실행하지 않습니다.')
