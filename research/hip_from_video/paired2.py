import sys,glob,os,re,io,contextlib,json,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/home/user/swing-optimizer-pro/backend')
import numpy as np,analyzer as A
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
S='/tmp/claude-0/s/221596973809/scratchpad/'
KEY=['r.ASIS_study','L.ASIS_study','r.PSIS_study','L.PSIS_study','r_shoulder_study','L_shoulder_study','C7_study','r_knee_study','L_knee_study','r_ankle_study','L_ankle_study','r_toe_study','L_toe_study']
def raw(f):
    L=open(f,encoding='latin1').read().split('\n'); fs=float(L[2].split('\t')[0]); R=[l.split('\t') for l in L[5:] if l.strip()]; n=max(map(len,R)); D=np.full((len(R),n),np.nan)
    for i,r in enumerate(R):
        for j,v in enumerate(r):
            try: D[i,j]=float(v)
            except: pass
    m=(n-2)//3; P=D[:,2:2+3*m].reshape(len(R),m,3)/1000.; P[np.abs(P).max(2)>6]=np.nan
    return fs,np.stack([P[...,0],P[...,2],-P[...,1]],-1)     # Y up
def phone(f):
    with contextlib.redirect_stdout(io.StringIO()): d=A.fill_gaps(A.RefinedHittingOptimizer(80,1.8).load_trc_file(f)); h=A.hand_peak_time(d)
    t=d['Time'].values.astype(float); fs=1/np.median(np.diff(t)); lp=lambda v:A.butter_lowpass_filter(v,15.,fs)
    return fs,t-t[0],np.stack([np.column_stack([lp(d[f'{k}_{x}'].values.astype(float)) for x in 'XYZ']) for k in KEY],1),h-t[0]
def prof(P,fs):
    k=max(1,round(.02*fs)); v=np.linalg.norm(P[2*k:]-P[:-2*k],axis=2)/(2*k/fs); v[v>14]=np.nan; s=np.nan_to_num(np.nanmedian(v,axis=1)); s=A.butter_lowpass_filter(s,8.,fs); t=(np.arange(len(s))+k)/fs; return t,s
def kab(a,b):
    ca,cb=a.mean(0),b.mean(0); U,_,V=np.linalg.svd((a-ca).T@(b-cb)); R=V.T@np.diag([1,1,np.sign(np.linalg.det(V.T@U.T))])@U.T; return R,cb-R@ca
def align(lf,LP,of,ot,OP,hp):
    tl,sl=prof(LP,lf); to,so=prof(OP,of); g=np.arange(-1,1,.01); so_=np.interp(hp+g*0.8,to,so); best=[]
    for c in np.arange(max(tl[0]+.8,.8),tl[-1]-.8,.01):
        x=np.interp(c+g*0.8,tl,sl); best.append((np.corrcoef(x,so_)[0,1]*min(x.max(),so_.max())/max(x.max(),so_.max()),c))
    best.sort(reverse=True); cand=[]
    for r,c in best:
        if all(abs(c-q)>.15 for _,q in cand): cand.append((r,c))
        if len(cand)==3: break
    out=None
    def pts(c,taus):
        A_=[];T=[]
        for u in taus:
            i=int(round((c+u)*lf)); 
            if 0<=i<len(LP):
                q=LP[i][np.isfinite(LP[i][:,0])]
                if len(q)>12: A_.append(cKDTree(q)); T.append(np.array([[np.interp(hp+u,ot,OP[:,m,x]) for x in range(3)] for m in range(len(KEY))]))
        return A_,T
    for _,c in cand:
        K,T=pts(c,np.arange(-.7,.35,.15))
        if len(K)<4: continue
        for y in np.radians(np.arange(0,360,30)):
            R=np.array([[np.cos(y),0,np.sin(y)],[0,1,0],[-np.sin(y),0,np.cos(y)]]); al=np.concatenate(T); cen=np.mean([k.data.mean(0) for k in K],0); t=cen-R@al.mean(0)
            for it in range(14):
                src=[];dst=[];dd=[]
                for k,x in zip(K,T):
                    d,i=k.query(x@R.T+t); src.append(x);dst.append(k.data[i]);dd.append(d)
                src=np.concatenate(src);dst=np.concatenate(dst);dd=np.concatenate(dd); w=dd<=np.percentile(dd,80); R,t=kab(src[w],dst[w])
            e=np.sqrt((dd[w]**2).mean())
            if R[1,1]>.97 and (out is None or e<out[0]): out=(e,c,R,t)
    if out is None: return None
    e,c,R,t=out; bb=None
    for dc in np.arange(-.12,.121,.01):     # refine sync on the fast part
        K,T=pts(c+dc,np.arange(-.3,.12,.03)); dd=np.concatenate([k.query(x@R.T+t)[0] for k,x in zip(K,T)]); v=np.sort(dd)[:int(.8*len(dd))].mean()
        if bb is None or v<bb[0]: bb=(v,c+dc)
    return e,bb[1],R,t
def cluster_rate(LP,lf,i,cen,rad,tilt=None):
    """turn rate (deg/s, about vertical) of the marker cluster near cen, frames i-1..i+1"""
    a=LP[i-1];b=LP[i+1]; a=a[np.isfinite(a[:,0])]; b=b[np.isfinite(b[:,0])]
    a=a[np.linalg.norm((a-cen)*[1,rad[1],1],axis=1)<rad[0]]
    if len(a)<3 or len(b)<3: return np.nan
    T=cKDTree(b); d,j=T.query(a); 
    if (d<.16).sum()<3: return np.nan
    a=a[d<.16]; b=b[j[d<.16]]; bst=None; n=len(a)
    from itertools import combinations
    for c in list(combinations(range(n),3))[:120]:
        c=list(c)
        if np.linalg.norm(np.cross(a[c[1]]-a[c[0]],a[c[2]]-a[c[0]]))<.004: continue
        R,t=kab(a[c],b[c]); r=np.linalg.norm(a@R.T+t-b,axis=1); w=r<.006
        if w.sum()>=3 and (bst is None or w.sum()>bst[0].sum() or (w.sum()==bst[0].sum() and r[w].mean()<bst[1])): bst=(w,r[w].mean())
    if bst is None: return np.nan
    R,t=kab(a[bst[0]],b[bst[0]]); return np.degrees((R[0,2]-R[2,0])/2)*lf/2
def pk(s,lo,hi):
    i=lo+int(np.nanargmax(s[lo:hi])); q=s[i-1]-2*s[i]+s[i+1]; return i+(np.clip(.5*(s[i-1]-s[i+1])/q,-1,1) if q else 0)
def one(a):
    f,g=a
    try:
        lf,LP=raw(f); of,ot,OP,hp=phone(g); z=align(lf,LP,of,ot,OP,hp)
        if z is None: return a,None,'no fit'
        e,c,R,t=z; tau=np.arange(-.30,.16,.005); Q=np.stack([np.column_stack([np.interp(hp+tau,ot,OP[:,m,x]) for x in range(3)])@R.T+t for m in range(len(KEY))],1)
        hc=Q[:,:4].mean(1); sc=Q[:,4:7].mean(1); fr=np.arange(int((c-.30)*lf),int((c+.15)*lf)); fr=fr[(fr>1)&(fr<len(LP)-2)]; ft=fr/lf-c
        H=[];T=[]
        for i,u in zip(fr,ft):
            k=np.argmin(abs(tau-u)); H.append(cluster_rate(LP,lf,i,hc[k],(.24,1.6))); T.append(cluster_rate(LP,lf,i,sc[k],(.27,1.3)))
        def clean(x):
            x=np.array(x); ok=np.isfinite(x)&(abs(x)<1700)
            if ok.mean()<.6: return None,ok.mean()
            x=np.interp(np.arange(len(x)),np.flatnonzero(ok),x[ok]); from scipy.signal import medfilt
            return A.butter_lowpass_filter(medfilt(x,5),15.,lf),ok.mean()
        h,ho=clean(H); s,so=clean(T)
        if h is None or s is None: return a,None,f'markers lost {ho:.2f} {so:.2f}'
        yr=lambda v:np.degrees(np.gradient(np.unwrap(-np.arctan2(v[:,2],v[:,0])),.005))
        ph=yr(Q[:,1]-Q[:,0]); ps=yr(Q[:,5]-Q[:,4])
        sg=np.sign(np.sum(ph[20:62])); return a,dict(h=np.interp(tau,ft,sg*h).tolist(),ph=(sg*ph).tolist(),ps=(sg*ps).tolist(),ls=np.interp(tau,ft,sg*s).tolist(),e=float(e*100),ok=float(ho)),''
        r=[]
        for X,Y,tt in((sg*h,sg*s,ft),(sg*ph,sg*ps,tau)):
            lo=np.searchsorted(tt,-.25)+1; hi=np.searchsorted(tt,.10); i=pk(X,lo,hi); st=1/(tt[1]-tt[0]); j=pk(Y,max(lo,int(i-.15*st)),min(len(Y)-1,int(i+.15*st)))
            r.append((np.interp(i,np.arange(len(tt)),tt)*1e3,np.interp(j,np.arange(len(tt)),tt)*1e3,X[int(round(i))],Y[int(round(j))]))
        return a,[float(x) for q in r for x in q]+[e*100,float(np.corrcoef(np.interp(tau[10:80],ft,h),ph[10:80])[0,1]),float(np.corrcoef(np.interp(tau[10:80],ft,s),ps[10:80])[0,1])],''
    except Exception as ex: return a,None,repr(ex)[:90]
def pairs(ids):
    P=[]
    for f in sorted(glob.glob(S+'lab11/*.trc')):
        s,k=re.search(r'_(\d{4})_(\d{4})',f).groups(); k=int(k)-1
        g=[x for x in glob.glob(S+'cu120/*.trc') if re.search(rf'__{s}_120fps{"_"+str(k) if k else ""}\.trc$',x)]
        if g and s in ids: P.append((f,g[0]))
    return P
if __name__=='__main__':
    P=pairs(sys.argv[1].split(',')); 
    with ProcessPoolExecutor(4) as x: R=list(x.map(one,P))
    json.dump({re.search(r'_(\d{4}_\d{4})',f).group(1):[os.path.basename(g).split('__')[0],r] for (f,g),r,m in R if r},open(S+'curves.json','w'))
