"""ProMoNet (English checkpoint, VCTK voices, no adaptation) on a Polish clip, melody unchanged: does it keep the sounds? Usage: LINE NUMBER, in a folder with pmo/ (venv pmn)"""
import torch,torchaudio,time,promonet,os,sys
torch.set_num_threads(4)
H=os.path.expanduser("~/.cache/lektor-bench/learn/hand/acc/")
n=int(sys.argv[1]); a=promonet.load.audio(H+f"{n:04d}.wav")
print(n,"audio %.1f s"%(a.shape[-1]/promonet.SAMPLE_RATE),flush=True)
F={}
for k in("loudness","pitch","periodicity","ppg"):
    t=time.time(); r=promonet.preprocess.from_audio(a,features=[k]); r=r[0] if isinstance(r,(tuple,list)) else r
    F[k]=r; print(" ",k,tuple(r.shape),"%.1f s"%(time.time()-t),flush=True)
torch.save(F,f"pmo/{n}.pt")
for sp in(10,30):
    t=time.time(); y=promonet.synthesize.from_features(F["loudness"],F["pitch"],F["periodicity"],F["ppg"],speaker=sp)
    torchaudio.save(f"pmo/{n}-{sp}.wav",y.detach().cpu().reshape(1,-1),promonet.SAMPLE_RATE); print("  synth",sp,"%.1f s"%(time.time()-t),flush=True)
