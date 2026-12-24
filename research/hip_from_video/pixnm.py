import sys,json,os,re,io,contextlib,time; sys.path.insert(0,'/home/user/swing-optimizer-pro/backend'); sys.path.insert(0,'/home/user/swing-optimizer-pro/research/bat_tracking')
import numpy as np,cv2,analyzer as A,batcap as B
from scipy.signal import medfilt
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1); S='/tmp/claude-0/s/221596973809/scratchpad/'; dt=1/120.; TA=np.arange(-.30,.16,.005)
OUT=S+'pixnm/'; os.makedirs(OUT,exist_ok=True)
KR=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(19,19))
def NM(a):
    o=cv2.morphologyEx(a,cv2.MORPH_OPEN,KR); m=((a.astype(int)-o)>28).astype(np.uint8); m=cv2.dilate(m,np.ones((7,7),np.uint8)); return np.where(m>0,cv2.medianBlur(o,5),a)
def cnt(f): c=cv2.VideoCapture(f); return int(c.get(7))
def job(a):
    k,n,c=a; fo=OUT+f'{k}_{c}.json'
    if os.path.exists(fo): return k,c,'have'
    s,i=k.split('_'); i=int(i)-1; tr=f'{s}_120fps'+(f'_{i}' if i else ''); vid=lambda q:S+f'cuvid/{n}__Videos__{q}__InputMedia__{tr}__{tr}.mov'
    try:
        o='Cam1' if c=='Cam0' else 'Cam0'
        if not(os.path.exists(vid(c)) and os.path.exists(vid(o))): return k,c,'no video'
        kp=B.hitter_keypoints(S+f'cuvid/{n}__Videos__{c}__OutputPkl__{tr}_keypoints.pkl'); K,dist=B.calib(S+f'cuvid/{n}__Videos__{c}__cameraIntrinsicsExtrinsics.pickle')
        t,P=B.read_trc(S+f'cu120/{n}__{tr}.trc'); b=None
        def tryo(q):
            nonlocal b
            try: r=B.fit_pose(P,kp,q,K,dist)
            except Exception: return
            if b is None or r[2]<b[2]: b=(*r,q)
        for q in range(-10,max(60,len(kp)-len(t)+30),8): tryo(q)
        for st in(3,1):
            c0=b[4]; [tryo(c0+j*st) for j in((-2,-1,1,2) if st==3 else (-3,-2,-1,1,2,3))]
        rv,tv,err,_,off=b; nv={q:cnt(vid(q)) for q in(c,o)}; use=c if abs(nv[c]-len(kp))<=abs(nv[o]-len(kp)) else o; amb=nv[c]==nv[o]
        with contextlib.redirect_stdout(io.StringIO()): d=A.fill_gaps(A.RefinedHittingOptimizer(80,1.8).load_trc_file(S+f'cu120/{n}__{tr}.trc')); h=A.hand_peak_time(d)
        td=d['Time'].values; f0=int(round((h-td[0])*120))+off; T=np.arange(-.32,.18,dt); M=np.column_stack([np.interp(h+T,td,d[f'midHip_{x}'].values) for x in 'XYZ'])
        pj=lambda p:cv2.projectPoints(np.asarray(p,float).reshape(-1,3),rv,tv,K,dist)[0][:,0]
        cap=cv2.VideoCapture(vid(use)); fr={}; i=0; a0,a1=f0-37,f0+20
        while i<=a1:
            ok,im=cap.read()
            if not ok: break
            if i>=a0: fr[i]=NM(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
            i+=1
        Hh,Ww=next(iter(fr.values())).shape; dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); bands={'hip':(-.10,.06),'low':(.02,.16)}; W={q:[] for q in bands}; Qf=[]; tt=[]
        for fi in range(a0,a1):
            if fi not in fr or fi+1 not in fr: continue
            tau=(fi-f0+.5)*dt; m3=np.array([np.interp(tau,T,M[:,q]) for q in range(3)]); p=pj([m3,m3+[0,.1,0]]); ppm=np.linalg.norm(p[1]-p[0])/.1; q=kp[min(max(fi,0),len(kp)-1)]; c0=q[8,:2] if q[8,2]>.3 else p[0]; tt.append(tau); pad=32
            Y0,Y1=max(0,int(c0[1]-.10*ppm)-pad),min(Hh,int(c0[1]+.16*ppm)+pad); X0,X1=max(0,int(c0[0]-.17*ppm)-pad),min(Ww,int(c0[0]+.17*ppm)+pad)
            if Y1-Y0<48 or X1-X0<48: [W[g].append(np.nan) for g in bands]; Qf.append(np.nan); continue
            fl=dis.calc(fr[fi][Y0:Y1,X0:X1].copy(),fr[fi+1][Y0:Y1,X0:X1].copy(),None)[...,0]; xs=(np.arange(X0,X1)-c0[0])/ppm; g=abs(xs)<.15; G=np.column_stack([np.ones(g.sum()),np.sqrt(np.maximum(.17**2-xs[g]**2,0))])
            for nm,(u0,u1) in bands.items():
                y0,y1=max(0,int(c0[1]+u0*ppm)-Y0),int(c0[1]+u1*ppm)-Y0; y=np.median(fl[y0:y1],0)[g]/ppm/dt; w=np.ones(len(y))
                for _ in range(6): co=np.linalg.lstsq(G*w[:,None],y*w,rcond=None)[0]; rs=abs(y-G@co); w=1/np.sqrt(np.maximum(rs,.05))
                W[nm].append(np.degrees(co[1]))
                if nm=='hip': Qf.append(float(np.median(rs)))
        tt=np.array(tt); res={}
        for nm,w in W.items():
            w=np.array(w); ok=np.isfinite(w); w=np.interp(tt,tt[ok],w[ok]); res[nm]=np.interp(TA,tt,A.butter_lowpass_filter(medfilt(w,5),12.,120.)).tolist()
        R=cv2.Rodrigues(np.array(rv))[0]; C=(-R.T@np.ravel(tv)); r=np.nanmedian(P['RHip'][:20]-P['LHip'][:20]+P['RShoulder'][:20]-P['LShoulder'][:20],0); r[1]=0; r/=np.linalg.norm(r); f=np.cross([0,1,0],r); q=C-np.nanmedian(P['midHip'][:20],0); q[1]=0; q/=np.linalg.norm(q)
        json.dump(dict(n=n,az=float(np.degrees(np.arctan2(q@r,q@f))),err=float(err),off=int(off),use=use,own=c,amb=bool(amb),nv=[len(kp),nv[c],nv[o]],resid=float(np.nanmedian(Qf)),**res),open(fo,'w')); return k,c,'ok'
    except Exception as e: return k,c,repr(e)[:100]
if __name__=='__main__':
    C=json.load(open(S+'curves.json')); J=[(k,v[0],c) for k,v in C.items() for c in('Cam0','Cam1') if os.path.exists(S+f'pix/{k}_{c}.json') and 5<json.load(open(S+f'pix/{k}_{c}.json'))['az']*(-1 if v[0]=='Joe' else 1)<36]
    if len(sys.argv)>1: J=[j for j in J if j[1] in sys.argv[1].split(',')]
    t0=time.time()
    with ProcessPoolExecutor(4) as x:
        import collections; z=collections.Counter()
        for r in x.map(job,J): z[r[2]]+=1
    print(dict(z),round(time.time()-t0),'s')
