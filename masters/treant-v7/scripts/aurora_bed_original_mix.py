import numpy as np, wave
def load(p):
    w=wave.open(p); n=w.getnchannels()
    return np.frombuffer(w.readframes(w.getnframes()),np.int16).astype(np.float32).reshape(-1,n)/32768
def save(p,x):
    pcm=(np.clip(x,-1,1)*32767).astype(np.int16)
    w=wave.open(p,'wb'); w.setnchannels(2); w.setsampwidth(2); w.setframerate(48000); w.writeframes(pcm.tobytes()); w.close()
sr=48000; NS=int(25.0*sr)
A=load("aurora.wav")
end=len(A)
R=A[::-1].copy()
Ap=np.concatenate([A,np.zeros((int(3.0*sr),2),np.float32)])
xf=int(3.0*sr); j0=end-xf//2
ext=np.zeros((NS+xf,2),np.float32)
ext[:j0]=Ap[:j0]
t=np.linspace(0,1,xf)[:,None]
ext[j0:j0+xf]=Ap[j0:j0+xf]*np.cos(t*np.pi/2) + R[:xf]*np.sin(t*np.pi/2)
rest=NS-(j0+xf)
ext[j0+xf:NS]=R[xf:xf+rest]
ext=ext[:NS]
tt=np.arange(NS)/sr
pts_t=[0, 5.5, 6.5, 9.0, 10.0, 11.0, 13.0, 13.8, 16.8, 18.0, 19.5, 21.0, 23.6, 25.0]
pts_g=[8.5, 8.5, 9.7, 9.7, 8.5, 1.0, 0.0, -1.0, -1.0, 0.0, 0.0, -2.0, -2.0, -2.0]
g=np.interp(tt,pts_t,pts_g)
fade=np.ones(NS); k=int(1.0*sr); fade[-k:]=np.cos(np.linspace(0,np.pi/2,k))**2
BG_GAIN=-1.5
bg=ext*10**(g[:,None]/20)*fade[:,None]*10**(BG_GAIN/20)
save("bg_aurora.wav",bg)
print("crossfade", round(j0/sr,2), "to", round((j0+xf)/sr,2))
