"""Two ways to turn a tracked centre-of-mass path into vertical ground force (body weights).

d: {'t': s, 'com': (n,3) m with Y up, 'fs': Hz, 'hp': time of fastest hands}. Both return
acceleration / g on `tau`; add 1 for the force in body weights."""
import numpy as np
from scipy.signal import butter, filtfilt

g = 9.81
tau = np.arange(-.45, .2501, .01)


def lp(x, fc, fs):
    b, a = butter(4, fc / (fs / 2))
    return filtfilt(b, a, x, axis=0)


def simple(d,fc,ax=1):
    y=lp(d['com'][:,ax],fc,d['fs']); a=np.gradient(np.gradient(y,1/d['fs']),1/d['fs'])/g; return np.interp(d['hp']+tau,d['t'],a)

def physics(d,lam):
    """COM path closest to the tracked one with force >= 0 (feet can't pull), <= 3 BW, and smooth force change."""
    fs=d['fs']; i0=max(0,int((d['hp']-1.0)*fs)); i1=min(len(d['t']),int((d['hp']+.6)*fs)); y=d['com'][i0:i1,1]; n=len(y); h=1/fs
    D=np.zeros((n-2,n)); 
    for i in range(n-2): D[i,i:i+3]=np.array([1,-2,1])/h**2/g
    J=np.diff(np.eye(n-2),axis=0)/h; H=np.eye(n)/.01**2+(lam**2)*D.T@J.T@J@D; b=y/.01**2; rho=50.; u=np.zeros(n-2); a=np.zeros(n-2)
    M=np.linalg.inv(H+rho*D.T@D); m0=y.mean(); b0=(y-m0)/.01**2
    for _ in range(300):
        x=M@(b0+rho*D.T@(a-u)); Dx=D@x; a=np.clip(Dx+u,-1.,2.); u+=Dx-a
    f=np.concatenate([[a[0]],a,[a[-1]]]); return np.interp(d['hp']+tau,d['t'][i0:i1],f),float(np.abs(x+m0-y).max()*100)
