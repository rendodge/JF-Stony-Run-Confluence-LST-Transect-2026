import sys, json, numpy as np, rasterio
from rasterio.enums import Resampling
from pyproj import Transformer
tif=sys.argv[1]; meta=json.load(open('/tmp/work/meta.json'))
r=rasterio.open(tif); F=8
G=r.read(1,out_shape=(r.height//F,r.width//F),resampling=Resampling.average).astype(float)
A=r.read(4,out_shape=(r.height//F,r.width//F),resampling=Resampling.nearest)
G[A<255]=np.nan
tr=r.transform*rasterio.Affine.scale(r.width/G.shape[1],r.height/G.shape[0]); inv=~tr
FT=0.3048006096
tf=Transformer.from_crs(4326,r.crs,always_xy=True)
def sample(E,N):
    c,rw=inv*(E,N); c=np.floor(c).astype(int); rw=np.floor(rw).astype(int)
    ok=(c>=0)&(c<G.shape[1])&(rw>=0)&(rw<G.shape[0]); v=np.full(E.shape,np.nan); v[ok]=G[rw[ok],c[ok]]; return v
B=4  # block 4x4 thermal px
res={}
for k,m in meta.items():
    T=np.load(f'/tmp/work/{k}.npy'); h,w=T.shape
    Tb=T.reshape(h//B,B,w//B,B).mean((1,3))
    rr,cc=np.mgrid[0:h//B,0:w//B]; x=((cc+0.5)*B-w/2); y=(h/2-(rr+0.5)*B)
    E0,N0=tf.transform(m['GPSLongitude'],m['GPSLatitude'])
    gsd0=float(m['RelativeAltitude'])*12e-6/9.1e-3/FT  # ft per px
    yaw0=np.radians(float(m['GimbalYawDegree']))
    t=Tb.ravel(); x=x.ravel(); y=y.ravel()
    def score(dE,dN,s,dr,sub=slice(None)):
        yw=yaw0+np.radians(dr); g=gsd0*s
        E=E0+dE+g*(x[sub]*np.cos(yw)+y[sub]*np.sin(yw)); N=N0+dN+g*(-x[sub]*np.sin(yw)+y[sub]*np.cos(yw))
        v=sample(E,N); ok=~np.isnan(v)
        if ok.sum()<200: return -1,ok.mean(),None
        return np.corrcoef(v[ok],t[sub][ok])[0,1],ok.mean(),(v,ok)
    best=(-2,)
    sub=slice(None,None,7)
    for s in (1.0,1.06,1.12,1.18,1.24,1.30,1.36,1.42):
      for dr in (-6,-3,0,3):
        for dE in np.arange(-80,81,6):
          for dN in np.arange(-80,81,6):
            c,f,_=score(dE,dN,s,dr,sub)
            if c>best[0]: best=(c,dE,dN,s,dr,f)
    c,dE,dN,s,dr,f=best
    for step in (2,0.7):
      for s2 in (s-0.02,s,s+0.02):
        for dr2 in (dr-1,dr,dr+1):
          for e in np.arange(dE-3*step,dE+3.1*step,step):
            for n in np.arange(dN-3*step,dN+3.1*step,step):
              cc_,ff,_=score(e,n,s2,dr2,sub)
              if cc_>best[0]: best=(cc_,e,n,s2,dr2,ff)
      c,dE,dN,s,dr,f=best
    cfull,ffull,vo=score(dE,dN,s,dr)
    if vo is not None:
        v,ok=vo; np.save(f'/tmp/work/{k}_pairs.npy',np.c_[v[ok],t[ok]])
    res[k]=dict(r=round(float(cfull),3),overlap=round(float(ffull),2),dE_ft=float(dE),dN_ft=float(dN),scale=s,drot=dr,time=m['DateTimeOriginal'])
    print(k,res[k],flush=True)
json.dump(res,open('/tmp/work/reg.json','w'),indent=1)
