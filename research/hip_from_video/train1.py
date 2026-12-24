import json,sys,glob,re,os,io,contextlib; sys.path.insert(0,'/tmp/claude-0/s/221596973809/scratchpad')
from paired2 import *
tau=np.arange(-.30,.16,.005); TT=np.arange(-.25,.081,.01)
SEG=[('hip','L.ASIS_study','r.ASIS_study'),('rawhip','LHip','RHip'),('sho','L_shoulder_study','r_shoulder_study'),('rawsho','LShoulder','RShoulder'),('knee','LKnee','RKnee'),('ank','LAnkle','RAnkle'),('thL','LKnee','LHip'),('thR','RKnee','RHip'),('shkL','LAnkle','LKnee'),('shkR','RAnkle','RKnee'),('ftL','LBigToe','LHeel'),('ftR','RBigToe','RHeel'),('uaL','LElbow','LShoulder'),('uaR','RElbow','RShoulder')]
def feats(g,left):
    with contextlib.redirect_stdout(io.StringIO()): d=A.fill_gaps(A.RefinedHittingOptimizer(80,1.8).load_trc_file(g)); h=A.hand_peak_time(d)
    t=d['Time'].values.astype(float); fs=1/np.median(np.diff(t)); lp=lambda v:A.butter_lowpass_filter(v,12.,fs)
    X=lambda n:np.column_stack([lp(d[f'{n}_{x}'].values.astype(float)) for x in 'XYZ'])
    out={}; T=h+np.arange(-.45,.201,.01); body=(X('LHip')+X('RHip'))/2; s0=None
    sh=X('L_shoulder_study')-X('r_shoulder_study'); i0=int(np.argmin(abs(t-(h-.35)))); f0=np.arctan2(-sh[i0,2],sh[i0,0]); m=-1 if left else 1
    H=np.linalg.norm(X('Neck')-(X('LAnkle')+X('RAnkle'))/2,axis=1)[i0]
    for n,a,b in SEG:
        if left and n[-1] in 'LR': pass
        if left: sw=lambda k:k.replace('L.ASIS','@').replace('r.ASIS','L.ASIS').replace('@','r.ASIS') if 'ASIS' in k else (k.replace('L_sh','@').replace('r_sh','L_sh').replace('@','r_sh') if '_sh' in k else ({'L':'R','R':'L'}[k[0]]+k[1:])); a_,b_=sw(a),sw(b)
        else: a_,b_=a,b
        v=X(a_)-X(b_); an=np.unwrap(-np.arctan2(v[:,2],v[:,0])); r=np.gradient(an,1/fs)*m; el=v[:,1]/H
        ang=an*m; ang=ang-ang[i0]
        out[n+'_w']=np.interp(T,t,np.degrees(r))/500; out[n+'_a']=np.interp(T,t,ang); out[n+'_e']=np.interp(T,t,el)*3
    c,s_=np.cos(-f0),np.sin(-f0); bv=np.gradient(body,1/fs,axis=0)/H; bx=bv[:,0]*np.cos(f0)-bv[:,2]*np.sin(f0); bz=(bv[:,0]*np.sin(f0)+bv[:,2]*np.cos(f0))*m
    out['bx']=np.interp(T,t,bx*m if False else bx); out['bz']=np.interp(T,t,bz); out['by']=np.interp(T,t,bv[:,1])
    return out
def job(a):
    k,n,g=a
    try: return k,feats(g,n=='Joe')
    except Exception as e: return k,repr(e)
if __name__=='__main__':
    C=json.load(open(S+'curves.json')); J=[]
    for k,(n,r) in C.items():
        s,i=k.split('_'); i=int(i)-1; J.append((k,n,S+f'cu120/{n}__{s}_120fps{"_"+str(i) if i else ""}.trc'))
    with ProcessPoolExecutor(4) as x: F=dict(x.map(job,J))
    print('errors',[ (k,v) for k,v in F.items() if isinstance(v,str)][:3])
    names=list(next(v for v in F.values() if not isinstance(v,str)))
    K=[];X=[];Y=[];P=[];Q=[];G=[]
    for k,(n,r) in C.items():
        h=np.array(r['h']);p=np.array(r['ph']);
        if isinstance(F[k],str) or h[20:72].max()<300 or p[20:72].max()<300: continue
        K.append(k);G.append(n);X.append([F[k][q] for q in names]);Y.append(np.interp(TT,tau,h));P.append(np.interp(TT,tau,p));Q.append(np.interp(TT,tau,r['ps']))
    np.savez(S+'train.npz',X=np.array(X),Y=np.array(Y),P=np.array(P),Q=np.array(Q),G=np.array(G),K=np.array(K),names=np.array(names),TT=TT); print(np.array(X).shape,np.array(Y).shape)
