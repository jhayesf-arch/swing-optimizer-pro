import json,glob,numpy as np,os
S='/tmp/claude-0/s/221596973809/scratchpad/'; Z=np.load(S+'train.npz'); X,Y,P,Q,G,TT,K=[Z[k] for k in('X','Y','P','Q','G','TT','K')]; names=list(Z['names']); tau=np.arange(-.30,.16,.005)
def view(k,n):   # camera on the hitter's back side, 0-35 deg
    b=None
    for c in('Cam0','Cam1'):
        f=S+f'pix/{k}_{c}.json'
        if os.path.exists(f):
            d=json.load(open(f)); a=d['az']*(-1 if n=='Joe' else 1)
            if 5<a<36 and d['err']<6: b=(d,a)
    return b
use=[i for i,(k,n) in enumerate(zip(K,G)) if view(k,n)]; X,Y,P,Q,G,K=[a[use] for a in(X,Y,P,Q,G,K)]; n=len(Y); hs=list(dict.fromkeys(G)); g=np.array([hs.index(x) for x in G])
V=[view(k,m)[0] for k,m in zip(K,G)]; F=np.array([np.interp(TT,tau,np.array(d['hip'])*(-1 if m=='Joe' else 1)) for d,m in zip(V,G)]); Fl=np.array([np.interp(TT,tau,np.array(d['low'])*(-1 if m=='Joe' else 1)) for d,m in zip(V,G)])
w=(TT>=-.25)&(TT<=0); ws=TT<=.05
def half(v):
    v=np.where(ws,v,-1e9); p=int(np.argmax(v)); b=np.flatnonzero(v[:p+1]<.5*v[p]); i=b[-1] if len(b) else 0; return (TT[i]+(.01*(.5*v[p]-v[i])/(v[i+1]-v[i]) if len(b) else 0))*1e3
hq=np.array([half(v) for v in Q]); hy=np.array([half(v) for v in Y])
def rep(nm,E,show=False):
    r=[np.corrcoef(e[w],y[w])[0,1] for e,y in zip(E,Y)]; he=np.array([half(v) for v in E]); er=he-hy; te=E[:,w].sum(1)*.01; tl=Y[:,w].sum(1)*.01
    M=lambda a:np.array([np.median(a[g==i]) for i in range(len(hs)) if (g==i).sum()>=5]); c=lambda a,b:np.corrcoef(a,b)[0,1] if a.std()>1e-6 else 0
    ld=hq-he; ll=hq-hy; me=M(ld)-M(ll)
    print(f'{nm:34s} r {np.median(r):.2f} | hip start err: bias {np.median(er):4.0f} typical {np.median(abs(er)):3.0f} ms | per-hitter lead: typical err {np.median(abs(me)):3.0f} max {abs(me).max():3.0f} ms, r between hitters {c(M(ld),M(ll)):.2f} | turn: bias {np.median(te-tl):4.0f} typical {np.median(abs(te-tl)):3.0f} deg r hitters {c(M(te),M(tl)):.2f}')
    if show:
        for i,h in enumerate(hs): m=g==i; print(f'   {h:7s} n={m.sum():2d} hip lead lab {np.median(ll[m]):4.0f} est {np.median(ld[m]):4.0f} opencap {np.median((hq-np.array([half(v) for v in P]))[m]):4.0f} | turn lab {np.median(tl[m]):.0f} est {np.median(te[m]):.0f} opencap {np.median(P[m][:,w].sum(1)*.01):.0f}')
print(n,'swings,',len(hs),'hitters'); rep('OpenCap now',P); rep('pixels, back-side camera (no training)',F,True)
E=np.array([np.mean([Y[g==j].mean(0) for j in range(len(hs)) if j!=g[i]],0) for i in range(n)]); rep('same curve for all (cheater)',E)
def sc(Fx):  # one global gain learned without the hitter
    o=np.zeros_like(Fx)
    for h in range(len(hs)): t=g!=h; o[g==h]=Fx[g==h]*np.median([(f[w]@y[w])/(f[w]@f[w]) for f,y in zip(Fx[t],Y[t])])
    return o
rep('pixels + one size factor',sc(F))
def cv(A):
    A=A.reshape(n,-1); out=np.zeros_like(Y)
    for h in range(len(hs)):
        tr=np.flatnonzero(g!=h); te=np.flatnonzero(g==h); best=None
        def fit(a,b,l):
            wa=np.array([1/np.sum(g[a]==g[i]) for i in a]); wa/=wa.sum(); mu=wa@A[a]; sd=np.sqrt(wa@(A[a]-mu)**2)+1e-3; U=(A[a]-mu)/sd; W_=(A[b]-mu)/sd; my=wa@Y[a]; s=np.sqrt(wa*len(a))[:,None]
            return my+(W_@(U*s).T/A.shape[1])@np.linalg.solve((U*s)@(U*s).T/A.shape[1]+l*np.eye(len(a)),(Y[a]-my)*s)
        for l in(.03,.1,.3,1,3,10):
            e=sum(((fit(tr[g[tr]!=q],tr[g[tr]==q],l)-Y[tr[g[tr]==q]])**2).mean() for q in range(len(hs)) if q!=h)
            if best is None or e<best[0]: best=(e,l)
        out[te]=fit(tr,te,best[1])
    return out
hip=X[:,[i for i,q in enumerate(names) if q.startswith(('hip_','rawhip'))]]
ln=lambda a:a/np.abs(a).max(1,keepdims=True)
rep('trained: OpenCap only',cv(hip)); rep('trained: pixels only',cv(np.concatenate([F/500,Fl/500],1))); B_=cv(np.concatenate([np.repeat(F/500,6,1),np.repeat(Fl/500,3,1),hip.reshape(n,-1)],1)); rep('trained: pixels + OpenCap',B_)
rep('average of pixels and trained',.5*sc(F)+.5*B_,True)
