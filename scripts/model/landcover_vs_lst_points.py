"""Does land cover predict drone LST? 300 random points inside the rotated thermal frame.
Samples calibrated LST (2 m mean), CBP land-cover class at the point, and canopy/impervious fraction within 10 m.
Usage: landcover_vs_lst_points.py <frame_dir> <lulc.tif> <lst_dCx10.tif> <out.png> <out.csv>"""
import sys, json, numpy as np, pandas as pd, rasterio, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from scipy.signal import fftconvolve
FR,LC,LSTF,OUT,CSV=sys.argv[1:6]
fr=json.load(open(FR+'/frame.json')); th=fr['theta']; crs=CRS.from_wkt(fr['crs']); FT=0.3048006096
PAD=60/FT; px=1/FT
u0,u1,v0,v1=fr['umin']-PAD,fr['umax']+PAD,fr['vmin']-PAD,fr['vmax']+PAD
W=int((u1-u0)/px); H=int((v1-v0)/px); cu,su=np.cos(th),np.sin(th)
A=rasterio.Affine(px*cu,px*su,u0*cu-v1*su,px*su,-px*cu,u0*su+v1*cu)
def warp(p,res,nod=None):
    o=np.full((H,W),np.nan,'float32')
    with rasterio.open(p) as s: reproject(rasterio.band(s,1),o,src_nodata=nod if nod is not None else s.nodata,dst_transform=A,dst_crs=crs,dst_nodata=np.nan,resampling=res)
    return o
def disk(r): y,x=np.mgrid[-r:r+1,-r:r+1]; return (x*x+y*y<=r*r).astype(float)
def fmean(a,r):
    k=disk(r); m=~np.isnan(a); s=fftconvolve(np.where(m,a,0),k,'same'); n=fftconvolve(m.astype(float),k,'same')
    o=s/np.maximum(n,1e-9); o[n<0.5*k.sum()]=np.nan; return o
lc=warp(LC,Resampling.nearest,0); lst=fmean(warp(LSTF,Resampling.bilinear,-9999)*0.1,2)
canf=fmean(np.where(np.isnan(lc),np.nan,np.isin(lc,[23,24,25,26,40,41,53,54]).astype(float)),10)
impf=fmean(np.where(np.isnan(lc),np.nan,np.isin(lc,[20,21,22,32]).astype(float)),10)
G=[('Water',[10,11,12,13,14],'#2c7bb6'),('Tree canopy',[26,40,41,53,54],'#1b7837'),('Tree canopy over impervious',[23,24,25],'#7fbf7b'),
   ('Turf / low veg / shrub',[27,34,35,37,38,43,44,46,51,52,61],'#a6d96a'),('Barren / other pervious',[15,28,36,42,45,50,60],'#dfc27d'),
   ('Structures (roofs)',[21],'#d7301f'),('Roads',[20],'#252525'),('Other impervious',[22,32],'#969696')]
Fu0,Fu1=(fr['umin']-u0)*FT,(fr['umax']-u0)*FT; Fv0,Fv1=(fr['vmin']-v0)*FT,(fr['vmax']-v0)*FT
rng=np.random.default_rng(300); rows=[]
while len(rows)<300:
    x=rng.uniform(Fu0,Fu1); y=rng.uniform(Fv0,Fv1); r,c=int(H-y),int(x)
    if np.isnan(lst[r,c]) or np.isnan(lc[r,c]) or lc[r,c]<=0: continue
    g=next((n for n,v,_ in G if lc[r,c] in v),None)
    if g is None: continue
    rows.append(dict(x_m=round(x-Fu0,1),y_m=round(y-Fv0,1),lc_code=int(lc[r,c]),lc_group=g,lst_C=float(lst[r,c]),canopy10=float(canf[r,c]),imperv10=float(impf[r,c])))
D=pd.DataFrame(rows); D.round(3).to_csv(CSV,index=False)
S=D.groupby('lc_group').lst_C.agg(['median','mean','count']).sort_values('median')
col={n:c for n,_,c in G}
# variance explained by class (one-way ANOVA R²) and by canopy/impervious fractions (OLS)
gm=D.groupby('lc_group').lst_C.transform('mean'); r2c=1-((D.lst_C-gm)**2).sum()/((D.lst_C-D.lst_C.mean())**2).sum()
X=np.c_[np.ones(len(D)),D.canopy10,D.imperv10]; b=np.linalg.lstsq(X,D.lst_C,rcond=None)[0]; r2f=1-((D.lst_C-X@b)**2).sum()/((D.lst_C-D.lst_C.mean())**2).sum()
print(S.round(1)); print('R2 class',round(r2c,2),'R2 canopy+imperv',round(r2f,2),b)
fig,(a,c)=plt.subplots(1,2,figsize=(19,8.5),gridspec_kw=dict(width_ratios=[1.15,1],wspace=0.42))
for i,(g,row) in enumerate(S.iterrows()):
    v=D.lst_C[D.lc_group==g]; jit=np.random.default_rng(i).uniform(-0.18,0.18,len(v))
    a.scatter(v,i+jit,s=16,color=col[g],edgecolor='k',lw=0.3,alpha=0.85)
    a.plot([row['median']]*2,[i-0.32,i+0.32],c='k',lw=2.2)
    a.text(D.lst_C.max()+1,i,f"{row['median']:.0f} °C  (n={int(row['count'])})",va='center',fontsize=8.5)
a.set_yticks(range(len(S))); a.set_yticklabels(S.index); a.set_xlim(D.lst_C.min()-2,D.lst_C.max()+20)
a.set_xlabel('Drone surface temperature (°C)'); a.set_title(f'(a) Land cover ranked by median LST\n300 random points; bar = median\nclass explains {r2c*100:.0f}% of LST variance',loc='left',fontsize=10)
sc=c.scatter(D.canopy10*100,D.lst_C,c=D.imperv10*100,cmap='Greys',vmin=0,vmax=100,s=24,edgecolor='k',lw=0.4)
k=np.polyfit(D.canopy10*100,D.lst_C,1); xx=np.array([0,100]); c.plot(xx,np.polyval(k,xx),c='#1b7837',lw=2)
r=np.corrcoef(D.canopy10,D.lst_C)[0,1]
c.set_xlabel('Tree canopy within 10 m (%)'); c.set_ylabel('Drone surface temperature (°C)')
c.set_title(f'(b) LST vs canopy within 10 m\nr = {r:.2f}; {k[0]*10:+.1f} °C per +10 % canopy\ncolour = impervious within 10 m',loc='left',fontsize=10)
plt.colorbar(sc,ax=c,label='Impervious within 10 m (%)')
fig.text(0.01,-0.03,"LST: drone thermal survey, July 1 2026 12:18–12:48 EDT, calibrated ±~4 °C (saturates above ~60 °C), 2 m mean at each point. Land cover: CBP 1 m LULC 2021/22. Points: uniform random within the rotated thermal frame (seed 300).",fontsize=7.5)
fig.savefig(OUT,dpi=170,bbox_inches='tight')
