import numpy as np, subprocess
sr=48000; NS=25*sr
def ld(p,ac=2):
    raw=subprocess.run(['ffmpeg','-v','error','-i',p,'-f','f32le','-ac',str(ac),'-ar','48000','-'],capture_output=True).stdout
    return np.frombuffer(raw,np.float32).reshape(-1,ac).copy()
def save(p,x):
    subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ac','2','-ar','48000','-i','-','-c:a','pcm_f32le',p],input=np.asarray(x,np.float32).tobytes(),check=True)
A='/workspace/videos/treant25/aurora/'
nat=ld(A+'native.wav'); bed=ld(A+'bed25.wav'); au=ld(A+'bg_aurora.wav'); sfx=ld(A+'sfx25.wav'); pre=ld(A+'mix_pre.wav')
cur=ld('/workspace/outputs/恩恩古樹王_25s_48fps_極光音.mp4')[:NS]
tt=np.arange(NS)/sr
# aurora gain curve used in the current pre-mix (fitted per 0.25 s)
g_t=[0,5.25,5.5,5.75,6.0,6.25,6.5,9.0,9.25,9.5,9.75,10.0,10.5,11.0,12.0,13.0,13.5,14.5,17.0,17.5,18.0,18.5,19.0,20.0,20.5,21.0,25.0]
g_v=[.841,.841,.829,.801,.769,.747,.733,.733,.744,.774,.76,.754,.946,1.0,.99,1.03,1.07,.944,.915,.885,.905,.955,1.0,1.1,1.19,1.259,1.259]
g=np.interp(tt,g_t,g_v)[:,None]
aur=au*g
# ---- continuation of segment-1 native ambience (post-roar tail 6.6-9.95 s), ping-pong with 1 s crossfades
s0,s1=6.60,9.95
src=nat[int(s0*sr):int(s1*sr)]
pieces=[src]+[src[::-1].copy(), src]*4
xf=int(1.0*sr)
ext=pieces[0].copy(); seams=[]
for p in pieces[1:]:
    t=np.linspace(0,1,xf)[:,None]
    a=ext[-xf:]*np.cos(t*np.pi/2); b=p[:xf]*np.sin(t*np.pi/2)
    seams.append(len(ext)-xf)
    ext=np.concatenate([ext[:-xf], a+b, p[xf:]])
# place so that source time 9.95 maps to timeline 9.95 (i.e. the continuation starts exactly where seg1 native ends)
start=s0
off=int(round(start*sr))
cont=np.zeros((NS,2),np.float32)
seg=ext[:NS-off]
cont[off:off+len(seg)]=seg
np.save('cont.npy',cont)
print('ext len',len(ext)/sr,'seams at', [round(s0+(s)/sr,2) for s in seams])
# new pre-mix for whole timeline: seg1 native + continuation + bed + aurora (no seg2 native, no sfx)
new_native=nat.copy()
J=10.0
# crossfade from original native to continuation between 9.90 and 10.00 (original native is still seg1 until ~9.966)
c0,c1=9.90,10.00
w=np.clip((tt-c0)/(c1-c0),0,1)[:,None]
w=0.5-0.5*np.cos(np.pi*w)
native_new=nat*(1-w)+cont*w
newpre=native_new+bed+aur
save('newpre.wav',newpre)
save('cont.wav',cont)
save('native_new.wav',native_new)
