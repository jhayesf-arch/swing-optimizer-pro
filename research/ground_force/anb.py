"""Cortex .anb analog files: volts per channel. 32 ch = 4 plates x (XAB,YBD,YAC,XDC,ZA,ZB,ZC,ZD)."""
import re,struct,numpy as np
def read(path):
    b=open(path,'rb').read(); names=[]; p=144; rate=None; nch=None; o=88; rng=None
    while o<len(b):
        code,typ,n=b[o],b[o+1],struct.unpack('<H',b[o+2:o+4])[0]
        if typ!=1 or code==0: break
        d=b[o+4:o+4+4*n]
        if code==0x0A: rate=struct.unpack('>f',bytes([d[1],d[0],d[3],d[2]]))[0]
        elif code==2: nch=struct.unpack('<H',d[2:4])[0]
        elif code==6: rng=np.frombuffer(d,'<i2')[:32]/1000.
        elif code==7: names.append(d.split(b'\0')[0].decode())
        o+=4+4*n
    n=(len(b)-o)//(2*nch); rem=(len(b)-o)-n*2*nch; o+=rem
    x=np.frombuffer(b[o:o+n*2*nch],'<i2').reshape(n,nch)*rng/32768.
    return rate,names,x,rem
