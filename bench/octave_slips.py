"""Clips whose pitch marks are read an octave up (a source of rough sound after pitch changes). Usage: x BENCH"""
import parselmouth,numpy as np
from parselmouth.praat import call
from scene_full import T
from scene_hand import SRC
from waves import MED
def pts(M,c):
    pt=call(call(M,"To Manipulation",.005,60.01,c),"Extract pitch tier");n=call(pt,"Get number of points");return np.array([(call(pt,"Get time from index",k),call(pt,"Get value at index",k)) for k in range(1,n+1)])
for t in T:
    f=SRC/f"{int(t[0]):04d}.wav"
    if t[1]=="R" or not f.exists(): continue
    M=parselmouth.Sound(str(f)).convert_to_mono();top=(2.6 if t[1]=="S1" else 2.)*MED[t[1],1]
    a=pts(M,top)
    if len(a)<8: continue
    med=np.median(a[:,1]);lo=np.array([np.median(a[abs(a[:,0]-x)<.15,1]) for x in a[:,0]]);k=a[:,1]>1.65*lo
    if k.sum()>2: print(t[0],t[1],"%d of %d"%(k.sum(),len(a)),"at",sorted({round(float(x),1) for x in a[k,0]}),t[5][:50])
