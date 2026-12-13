"""Predict air temperature at the 21 in-frame stops from LST, elevation and land cover.
Usage: airtemp_split.py <frame_dir> <lst_dCx10.tif> <dem1,dem2> <lulc.tif> <outdir>"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd, rasterio, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from scipy.signal import fftconvolve
FR,LST,DEMS,LC,OUT=sys.argv[1],sys.argv[2],sys.argv[3].split(','),sys.argv[4],sys.argv[5]
fr=json.load(open(FR+'/frame.json')); th=fr['theta']; crs=CRS.from_wkt(fr['crs']); FT=0.3048006096
PADm=60; px=1.0/FT; PAD=PADm/FT
u0,u1,v0,v1=fr['umin']-PAD,fr['umax']+PAD,fr['vmin']-PAD,fr['vmax']+PAD
W=int((u1-u0)/px); H=int((v1-v0)/px); cu,su=np.cos(th),np.sin(th)
A=rasterio.Affine(px*cu,px*su,u0*cu-v1*su,px*su,-px*cu,u0*su+v1*cu)
def warp(path,res,nod=None,scale=1):
    o=np.full((H,W),np.nan,'float32')
    with rasterio.open(path) as s: reproject(rasterio.band(s,1),o,src_nodata=nod if nod is not None else s.nodata,dst_transform=A,dst_crs=crs,dst_nodata=np.nan,resampling=res)
    return o*scale
def disk(r):
    y,x=np.mgrid[-r:r+1,-r:r+1]; return (x*x+y*y<=r*r).astype(float)
def focal_mean(a,r):
    k=disk(r); m=~np.isnan(a); s=fftconvolve(np.where(m,a,0),k,'same'); n=fftconvolve(m.astype(float),k,'same')
    out=s/np.maximum(n,1e-9); out[n<0.5*k.sum()]=np.nan; return out
lst=warp(LST,Resampling.bilinear,-9999,0.1)
dem=None
for d in DEMS:
    z=warp(d,Resampling.bilinear); dem=z if dem is None else np.where(np.isnan(dem),z,dem)
lc=warp(LC,Resampling.nearest,0)
canopy=np.where(np.isnan(lc),np.nan,np.isin(lc,[23,24,25,26,40,41,53,54]).astype(float))
G={'lst5':focal_mean(lst,5),'elev':dem,'canopy50':focal_mean(canopy,50)}
# stops -> grid indices
st=gpd.read_file(FR+'/AirTempStops_InThermalFrame_20260701.shp').to_crs(crs)
inv=~A; cols,rows=zip(*[inv*(x,y) for x,y in zip(st.geometry.x,st.geometry.y)])
rr=np.floor(rows).astype(int); cc=np.floor(cols).astype(int)
import os as _o
_OVF=_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..','..','data','derived','stop_overrides.csv')
OVR=pd.read_csv(_OVF).set_index('stop_orig') if _o.path.exists(_OVF) else None   # bridge-deck stops: DEM/land cover replaced (see file)
D=pd.DataFrame({'stop':st.stop,'stop_orig':st.stop_orig,'air':st.air_C,**{k:g[rr,cc] for k,g in G.items()}})
if OVR is not None:
    for so,o in OVR.iterrows():
        m=D.stop_orig==so; D.loc[m,'elev']=o.elev_m; D.loc[m,'canopy50']=o.canopy_frac

D.to_csv(OUT+'/model_split_stop_predictors.csv',index=False); print(D.round(2).to_string())
X=D[['lst5','elev','canopy50']].values; y=D.air.values; n=len(y)
def fit(Xt,yt):
    Xa=np.c_[np.ones(len(Xt)),Xt]; b=np.linalg.lstsq(Xa,yt,rcond=None)[0]; return b
def pred(b,Xs): return np.c_[np.ones(len(Xs)),Xs]@b
def rmse(a,b): return float(np.sqrt(np.mean((a-b)**2)))
sets={'LST+elev+canopy50':[0,1,2],'elev+canopy50':[1,2],'LST+elev':[0,1],'LST+canopy50':[0,2],'elev':[1],'canopy50':[2],'LST':[0]}
rng=np.random.default_rng(42)
# single 70/30 split (as requested)
idx=rng.permutation(n); te=idx[:7]; tr=idx[7:]
single={}
for nm,c in sets.items():
    b=fit(X[tr][:,c],y[tr]); single[nm]=dict(test_RMSE=round(rmse(y[te],pred(b,X[te][:,c])),2))
single['null (train mean)']=dict(test_RMSE=round(rmse(y[te],np.full(len(te),y[tr].mean())),2))
# repeated splits + LOOCV
R=[]
for nm,c in list(sets.items())+[('null (train mean)',None)]:
    errs=[]; wins=0
    rs=np.random.default_rng(0)
    for _ in range(2000):
        i=rs.permutation(n); t,s=i[:7],i[7:]
        if c is None: e=rmse(y[t],np.full(7,y[s].mean()))
        else: e=rmse(y[t],pred(fit(X[s][:,c],y[s]),X[t][:,c]))
        e0=rmse(y[t],np.full(7,y[s].mean())); wins+=e<e0; errs.append(e)
    loo=[]
    for k in range(n):
        m=np.arange(n)!=k
        loo.append(y[k]-(y[m].mean() if c is None else pred(fit(X[m][:,c],y[m]),X[[k]][:,c])[0]))
    bfull=None if c is None else fit(X[:,c],y)
    R.append(dict(model=nm,single_split_test_RMSE=single[nm]['test_RMSE'],repeated_median_RMSE=round(np.median(errs),2),repeated_IQR=f'{np.percentile(errs,25):.2f}–{np.percentile(errs,75):.2f}',
                  pct_splits_beating_null=round(100*wins/2000) if c is not None else None,LOOCV_RMSE=round(float(np.sqrt(np.mean(np.square(loo)))),2),
                  full_fit_coefs='' if c is None else '; '.join(f'{k}={v:.3f}' for k,v in zip(['int']+[['lst5','elev','canopy50'][j] for j in c],bfull))))
R=pd.DataFrame(R); R.to_csv(OUT+'/model_split_results.csv',index=False); pd.set_option('display.width',250); print(R.to_string())
print('test stops in single split:',sorted(D.stop.values[te].tolist()))
json.dump(dict(test_stops=sorted(map(int,D.stop.values[te])),train_stops=sorted(map(int,D.stop.values[tr]))),open(OUT+'/model_split_single_split.json','w'))
# exploratory prediction map, full model fitted on all 21
b=fit(X,y); P=b[0]+b[1]*G['lst5']+b[2]*G['elev']+b[3]*G['canopy50']
# flag extrapolation: outside training range of any predictor
ext=np.zeros_like(P,bool)
for j,k in enumerate(['lst5','elev','canopy50']): ext|=(G[k]<X[:,j].min())|(G[k]>X[:,j].max())
np.save(OUT+'/_pred.npy',P); np.save(OUT+'/_ext.npy',ext)
Wm,Hm=W*1.0,H*1.0
fig,ax=plt.subplots(figsize=(13,5.6))
im=ax.imshow(P,extent=[0,Wm,0,Hm],cmap='coolwarm',vmin=32,vmax=40)
ax.imshow(np.where(ext&~np.isnan(P),1,np.nan),extent=[0,Wm,0,Hm],cmap='Greys',alpha=0.55,vmin=0,vmax=1.4)
def tf(x,y): u=x*cu+y*su; v=-x*su+y*cu; return (u-u0)*FT,(v-v0)*FT
rect=gpd.read_file(FR+'/ThermalFrame_JonesFalls_20260701.shp').to_crs(crs); rx,ry=tf(*np.array(rect.geometry[0].exterior.coords).T); ax.plot(rx,ry,c='#4aa3ff',lw=1.2)
sx,sy=tf(st.geometry.x.values,st.geometry.y.values)
ax.scatter(sx,sy,c=y,cmap='coolwarm',vmin=32,vmax=40,s=135,edgecolor='k',lw=1.2,zorder=5)
for xx,yy,s in zip(sx,sy,st.stop): ax.annotate(str(s),(xx,yy),xytext=(4,4),textcoords='offset points',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
x0,y0=8,8; ax.add_patch(plt.Rectangle((x0,y0),50,4,fc='k',ec='k')); ax.add_patch(plt.Rectangle((x0+50,y0),50,4,fc='w',ec='k'))
for d in (0,50,100): ax.text(x0+d,y0+7,f'{d}',ha='center',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
ax.text(x0+110,y0+1,'m',fontsize=7)
nx,ny=su,cu; cx,cy=Wm-30,Hm-35
ax.annotate('',xy=(cx+nx*20,cy+ny*20),xytext=(cx-nx*20,cy-ny*20),arrowprops=dict(arrowstyle='-|>,head_width=0.5,head_length=1',color='k',lw=2.5))
ax.text(cx+nx*29,cy+ny*29,'N',ha='center',va='center',fontsize=12,fontweight='bold',path_effects=[pe.withStroke(linewidth=3,foreground='w')])
ax.set_xlim(0,Wm); ax.set_ylim(0,Hm); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor('#e6e6e6')
lo=R.set_index('model').loc['LST+elev+canopy50']
ax.set_title(f'EXPLORATORY predicted air temperature (°C)\n= {b[0]:.1f} + {b[1]:.3f}·LST + {b[2]:.3f}·elev − {abs(b[3]):.2f}·canopy50\n'
             f'held-out error {lo.repeated_median_RMSE} °C (null {R.set_index("model").loc["null (train mean)"].repeated_median_RMSE}); grey = outside training range; dots = measured',fontsize=9,pad=12)
plt.colorbar(im,ax=ax,fraction=0.025,pad=0.01,label='Air temperature (°C)')
fig.text(0.01,0.01,"LST: thermal imaging Katie O'Meara (5 m mean). Elevation: USGS 3DEP 1 m. Canopy: CBP 1 m LULC 2021/22, fraction within 50 m. Air temp: R. Dodge, July 1 2026. Time of walk not modelled.",fontsize=7)
fig.savefig(OUT+'/map_rotated_predicted_airtemp_EXPLORATORY.png',dpi=170,bbox_inches='tight')
