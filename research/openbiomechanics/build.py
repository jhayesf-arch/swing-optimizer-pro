import sys; sys.path.insert(0,'../../backend'); import numpy as np,pandas as pd,signals as SG
from concurrent.futures import ProcessPoolExecutor
O='data/'   # zip/, npy/ and meta.csv; see README; FT=np.arange(-.45,.201,.01); TT=np.arange(-.25,.081,.01); lp=SG.butter_lowpass_filter
SEG=[('rawsho','lsjc','rsjc'),('knee','lkjc','rkjc'),('ank','lajc','rajc'),('thL','lkjc','left_hip'),('thR','rkjc','right_hip'),('shkL','lajc','lkjc'),('shkR','rajc','rkjc'),('uaL','lejc','lsjc'),('uaR','rejc','rsjc'),('rawhip','left_hip','right_hip')]
SW={'left_hip':'right_hip','right_hip':'left_hip'}; sw=lambda k:SW.get(k) or ({'l':'r','r':'l'}[k[0]]+k[1:])
def one(a):
    k,L,J,F,left,mass=a; t=L.time.values; fs=1/np.median(np.diff(t)); 
    if len(t)<200: return None
    P=lambda n:np.column_stack([L[n+'_x'].values,L[n+'_z'].values,-L[n+'_y'].values]).astype(float)
    if L[[c for c in L if c.startswith(('l','r')) and c[-2]=='_']].isna().any().any(): L=L.drop(columns='session_swing').astype(float).interpolate(limit_direction='both')
    d=pd.DataFrame({'Time':t,**{f'{w}_{x}':P(n)[:,i] for w,n in(('LWrist','lwjc'),('RWrist','rwjc')) for i,x in enumerate('XYZ')}}); h=SG.hand_peak_time(d)
    if h is None or h-.5<t[0] or h+.2>t[-1]: return None
    X=lambda n:np.column_stack([lp(P(n)[:,i],12.,fs) for i in range(3)]); T=h+FT; m=-1 if left else 1; i0=int(np.argmin(abs(t-(h-.35)))); H=np.linalg.norm(X('thorax_prox')-(X('lajc')+X('rajc'))/2,axis=1)[i0]; f={}
    for n,p,q in SEG:
        if left: p,q=sw(p),sw(q)
        v=X(p)-X(q); an=np.unwrap(-np.arctan2(v[:,2],v[:,0]))*m; f[n+'_w']=np.interp(T,t,np.degrees(np.gradient(an,1/fs)))/500; f[n+'_a']=np.interp(T,t,an-an[i0]); f[n+'_e']=np.interp(T,t,v[:,1]/H)*3
    rate=lambda c:np.interp(h+TT,t,np.gradient(lp(np.degrees(np.unwrap(np.radians(J[c].values.astype(float)))),15.,fs),1/fs)); hip,tor=rate('pelvis_angle_z'),rate('torso_angle_z')
    hj=lp(np.degrees(np.unwrap(-np.arctan2(*(P(sw('left_hip') if left else 'left_hip')-P(sw('right_hip') if left else 'right_hip'))[:,[2,0]].T)))*m,15.,fs); hline=np.interp(h+TT,t,np.gradient(hj,1/fs))
    out=dict(k=k,left=left,mass=mass,x=np.array([f[q] for q in f]),names=list(f),hip=hip,tor=tor,hline=hline,contact=float(L.contact_time.iloc[0])-h,plant=float(L.fp_100_time.iloc[0])-h)
    if F is not None and len(F)>100:
        ft=F.time.values; tq=h+FT; W=mass*9.81; g=lambda c:np.interp(tq,ft,lp(np.nan_to_num(F[c].values.astype(float)),15.,1/np.median(np.diff(ft))))/W
        s=(1 if not left else -1); out['Ff']=np.column_stack([g('lead_force_x'),g('lead_force_z'),-s*g('lead_force_y'),g('rear_force_x'),g('rear_force_z'),-s*g('rear_force_y')])   # toward pitcher, up, toward plate
        I=lambda n:np.column_stack([np.interp(tq,t,X(n)[:,i]) for i in range(3)])*[1,1,1 if not left else -1]     # Y-up, plate side = +Z for a righty
        ld,rr=('r','l') if left else ('l','r'); out['pos']={'lead_ank':I(ld+'ajc'),'rear_ank':I(rr+'ajc'),'lead_hip':I('right_hip' if left else 'left_hip'),'rear_hip':I('left_hip' if left else 'right_hip'),'com':I('centerofmass'),'lead_kn':I(ld+'kjc'),'rear_kn':I(rr+'kjc')}
    return out
if __name__=='__main__':
    L=dict(tuple(pd.read_pickle(O+'npy/landmarks.pkl').groupby('session_swing'))); J=dict(tuple(pd.read_pickle(O+'npy/joint_angles.pkl').groupby('session_swing'))); F=dict(tuple(pd.read_pickle(O+'npy/force_plate.pkl').groupby('session_swing'))); M=pd.read_csv(O+'meta.csv').set_index('session_swing')
    A=[(k,L[k],J[k],F.get(k),M.hitter_side[k]=='L',M.session_mass_lbs[k]*.4536) for k in L if k in M.index]
    with ProcessPoolExecutor(4) as x: R=[r for r in x.map(one,A,chunksize=8) if r]
    for r in R: r['user']=int(M.user[r['k']])
    pd.to_pickle(R,O+'swings.pkl'); print(len(A),'->',len(R),'swings',len({r['user'] for r in R}),'hitters; with force',sum('Ff' in r for r in R))
    H=np.array([r['hip'] for r in R]);T=np.array([r['tor'] for r in R]);HL=np.array([r['hline'] for r in R]); print('hip peak',np.percentile(H.max(1),[10,50,90]).round(),'torso',np.percentile(T.max(1),[10,50,90]).round(),'hip line vs pelvis angle r',np.median([np.corrcoef(a,b)[0,1] for a,b in zip(H,HL)]).round(3),'peak ratio',np.median(HL.max(1)/H.max(1)).round(2)); print('contact after fastest hands ms',np.percentile([r['contact']*1e3 for r in R],[10,50,90]).round())
    import hip_video as V
    def hr(v):
        try: return V.half_rise(v)
        except Exception: return np.nan
    ld=np.array([hr(t)-hr(h_) for t,h_ in zip(T,H)]); lf=np.array([r['left'] for r in R]); print('hips lead torso ms 5/10/50/90/95',np.nanpercentile(ld,[5,10,50,90,95]).round(),'missing',np.isnan(ld).mean().round(2),'righty/lefty median',np.nanmedian(ld[~lf]).round(),np.nanmedian(ld[lf]).round(),'25-130 share',np.mean((ld>=25)&(ld<=130)).round(2),'torso/hip speed ratio 5/50/95',np.percentile(T.max(1)/H.max(1),[5,50,95]).round(2),'over 2x',(T.max(1)>2*H.max(1)).mean().round(2))
