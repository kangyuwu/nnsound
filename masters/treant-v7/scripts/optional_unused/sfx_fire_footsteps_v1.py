import numpy as np, wave
SR=48000; T=25.0; N=int(SR*T); out=np.zeros(N); rng=np.random.default_rng(7)
def band(x, lo, hi):
    X=np.fft.rfft(x); f=np.fft.rfftfreq(len(x),1/SR); X[(f<lo)|(f>hi)]=0; return np.fft.irfft(X,len(x))
def add(t, sig, g):
    i=int(t*SR); j=min(N,i+len(sig)); out[i:j]+=sig[:j-i]*g
def whoosh(d, lo=150, hi=2500, peak=0.6):
    n=int(d*SR); x=band(rng.standard_normal(n),lo,hi); t=np.linspace(0,1,n)
    env=np.where(t<peak, (t/peak)**2, ((1-t)/(1-peak))**1.5); return x*env/np.abs(x).max()
def burst(d=0.9):
    n=int(d*SR); x=band(rng.standard_normal(n),60,1800); t=np.arange(n)/SR
    env=np.minimum(t/0.015,1)*np.exp(-t/0.25); return x*env/np.abs(x).max()
def crackle(d, rate=35):
    n=int(d*SR); x=np.zeros(n)
    for k in rng.choice(n-2000, int(rate*d), replace=False):
        L=rng.integers(80,600); x[k:k+L]+=rng.standard_normal(L)*np.exp(-np.arange(L)/(L/4))*rng.uniform(0.3,1)
    x=band(x,900,9000); return x/np.abs(x).max()
def click():
    n=int(0.12*SR); t=np.arange(n)/SR; s=np.zeros(n)
    for f,a in ((2300,1),(3700,.6),(5900,.35)): s+=a*np.sin(2*np.pi*f*t)
    s=s*np.exp(-t/0.025); s[:int(.01*SR)]+=band(rng.standard_normal(int(.01*SR)),1500,8000); return s/np.abs(s).max()
def step():
    n=int(0.22*SR); x=band(rng.standard_normal(n),500,4500); t=np.arange(n)/SR
    grit=(rng.random(n)<0.04)*rng.standard_normal(n); x=x+band(grit,1500,7000)*3
    env=np.minimum(t/0.008,1)*np.exp(-t/0.06); x*=env; thud=np.sin(2*np.pi*90*t)*np.exp(-t/0.04)
    s=x/np.abs(x).max()+0.5*thud; return s/np.abs(s).max()
# footsteps on sandstone+snow while camera pulls back / she sets her stance
for t in (10.6,11.3,12.0,12.55): add(t, step(), 0.22)
# sword swing whoosh with fire hint (seg2 slash ~13s)
add(12.7, whoosh(0.8,300,4000,0.45), 0.30)
# armor dissolves -> particle shimmer whoosh
add(13.4, whoosh(3.0,1000,8000,0.4), 0.16); add(14.2, whoosh(2.4,60,600,0.5), 0.14)
# armor plates fly in & lock on (~16-17.6s): small whooshes + clicks
for t in (16.0,16.45,16.9,17.35,17.7):
    add(t-0.25, whoosh(0.3,600,5000,0.8), 0.10); add(t, click(), 0.28)
# flame ignition whoosh + burst as mantle wraps armor (~18.4s)
add(17.9, whoosh(1.0,80,3000,0.6), 0.40); add(18.5, burst(1.0), 0.45)
# crackling burn, steady to end
c=crackle(6.5); add(18.5, c*np.minimum(np.arange(len(c))/SR/0.8,1), 0.10)
r=whoosh(6.5,60,500,0.1); add(18.5, r, 0.10)
# seg3 flaming horizontal slash (~21.2-22.3) + burst
add(21.0, whoosh(1.0,120,3500,0.4), 0.42); add(21.6, burst(0.7), 0.25)
# planting the final pose: crunchy steps
for t in (22.6,23.05): add(t, step(), 0.28)
fade=np.ones(N); k=int(0.8*SR); fade[-k:]=np.linspace(1,0,k); out*=fade
out=np.clip(out,-0.98,0.98); pcm=(out*32767).astype(np.int16)
w=wave.open('sfx.wav','wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes()); w.close(); print('ok', np.abs(out).max())
