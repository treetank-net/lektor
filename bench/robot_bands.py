"""Clone against actress by kind of sound (s-like, vowels, pauses), frames matched in time, power per band, dB; and how well the melody was carried over (robot_melody.py). Usage: (venv/od) x BENCH"""
from robot_melody import *
f=lambda v:(lambda Z:(Z-Z.mean(0))/(Z.std(0)+1e-6))(np.maximum(bands(spec(v),E40),-60))
def pt(x):
    T,F=pitch(x); o=np.full(len(x)//240+2,np.nan); o[np.clip((T*100).round().astype(int),0,len(o)-1)]=12*np.log2(F/100); return o
A={k:[] for k in('sib','vow','pau')}; pw=lambda S:np.array([S[:,(q>=a)&(q<b)].mean(1) for a,b in BANDS]).T
for n,(a,t,s) in enumerate(LINES):
    y=level(cut(a,t)[1]); r=[]
    for k in('robot','melodia','kontrola'):
        x=sf.read(L/f'{n+1}-{k}.wav')[0]; p=dtw(f(x),f(y)); px,py=pt(x)[p[:,0]],pt(y)[p[:,1]]; g=(px==px)&(py==py); r.append(f"{k} {np.median(abs(px[g]-py[g])):.1f} st, corr {np.corrcoef(px[g],py[g])[0,1]:.2f}")
        if k=='robot':
            Sx,Sy=spec(x),spec(y); q=np.linspace(0,SR/2,Sx.shape[1]); X,Y=pw(Sx)[p[:,0]],pw(Sy)[p[:,1]]; e=Y.sum(1); hiY=Y[:,4:].sum(1)/Y[:,:3].sum(1); act=e>np.percentile(e,30)
            for nm,m in(('sib',act&(hiY>np.percentile(hiY[act],85))),('vow',act&(hiY<np.percentile(hiY[act],60))),('pau',e<np.percentile(e,12))): A[nm].append((X[m].mean(0),Y[m].mean(0)))
    print(n+1,' | '.join(r))
for k,v in A.items():
    X=np.mean([a for a,_ in v],0);Y=np.mean([b for _,b in v],0); print(k,'clone minus actress dB',np.round(10*np.log10(X/Y),1),'| actress level',np.round(10*np.log10(Y),0),'| per line top band',[round(float(10*np.log10(a[-1]/b[-1]))) for a,b in v],'6-8k',[round(float(10*np.log10(a[-2]/b[-2]))) for a,b in v])
w=sf.read(W/'in/wzor.wav')[0]; S=spec(w); e=S.sum(1); print('sample itself, loud frames, top bands vs .1-4k',np.round(10*np.log10(pw(S[e>np.percentile(e,40)]).mean(0)),0))
