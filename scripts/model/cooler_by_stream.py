"""Is it cooler by the stream? Air temp (21 walk stops) and drone LST (every pixel in the thermal frame) vs distance to the
open Jones Falls channel (USGS NHD flowline, FType 460). Druid Lake's artificial path is excluded; distance to the buried
Stony Run (NHD connector, FType 334) is reported for the stops for reference.
Usage: cooler_by_stream.py <repo_root> <NHDFlowline.shp> <out.png> <out_stops.csv> <out_bins.csv>"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd, rasterio, shapely, matplotlib
from scipy import stats
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
from statsmodels.formula.api import ols
R,NHD,OUT,OS,OB=sys.argv[1:6]; FT=0.3048006096
fl=gpd.read_file(NHD).to_crs(6488)
frame=gpd.read_file(R+'/data/frame/ThermalFrame_JonesFalls_20260701.shp').to_crs(6488).iloc[0].geometry
near=fl[fl.intersects(frame.buffer(1500/FT))]
JF=near[(near.gnis_name=='Jones Falls')&(near.ftype==460)].union_all()
SR=near[(near.gnis_name=='Stony Run')&(near.ftype==334)].union_all()
# stops
st=gpd.read_file(R+'/data/frame/AirTempStops_InThermalFrame_20260701.shp').to_crs(6488)
S=pd.read_csv(R+'/data/derived/model_split_stop_predictors.csv')
g={int(s):geom for s,geom in zip(st.stop,st.geometry)}
S['d_stream_m']=[round(JF.distance(g[s])*FT,1) for s in S.stop]
S['d_stony_buried_m']=[round(SR.distance(g[s])*FT,1) for s in S.stop]
S.round(3).to_csv(OS,index=False)
NEAR=20
n,f=S.air[S.d_stream_m<NEAR],S.air[S.d_stream_m>=NEAR]
r,p=stats.spearmanr(S.d_stream_m,S.air)
print(f"air: within {NEAR} m median {n.median():.1f} (n{len(n)}) vs {f.median():.1f} (n{len(f)}); spearman {r:.2f} p {p:.3g}")
m=ols('air~d_stream_m+elev',S).fit(); print('air ~ dist + elev', m.params.round(4).to_dict(), m.pvalues.round(3).to_dict())
print('r(dist, elev) =',round(np.corrcoef(S.d_stream_m,S.elev)[0,1],2))
# LST pixels
with rasterio.open(R+'/data/derived/thermal_surfaceTemp_20260701_1m_dCx10_EPSG6488.tif') as s: a=s.read(1).astype(float); T=s.transform
rr,cc=np.nonzero(a!=-9999); x,y=rasterio.transform.xy(T,rr,cc)
pts=shapely.points(np.array(x),np.array(y)); inn=shapely.contains(frame,pts)
d=shapely.distance(JF,pts[inn])*FT; t=a[rr,cc][inn]/10
edges=[0,10,20,40,60,100,200,400,900]; rows=[]
for lo,hi in zip(edges[:-1],edges[1:]):
    k=(d>=lo)&(d<hi); q=np.percentile(t[k],[25,50,75]); rows.append(dict(lo=lo,hi=hi,n_px=int(k.sum()),q25=q[0],median=q[1],q75=q[2]))
B=pd.DataFrame(rows).round(2); B.to_csv(OB,index=False); print(B)
ln,lf=np.median(t[d<NEAR]),np.median(t[d>=NEAR]); print(f"LST within {NEAR} m {ln:.1f} vs beyond {lf:.1f}")
XMAX=440
fig,ax=plt.subplots(1,2,figsize=(13,5.8),sharex=True)
A=ax[0]; A.axvspan(0,NEAR,color='#2c7bb6',alpha=.35,lw=0,zorder=0); A.axvline(NEAR,color='#2c7bb6',lw=1.5)
A.scatter(S.d_stream_m,S.air,s=70,c='#f4a582',edgecolor='k',lw=.6,zorder=3)
for _,q in S.iterrows(): A.annotate(int(q.stop),(q.d_stream_m,q.air),xytext=(4,3),textcoords='offset points',fontsize=7)
A.hlines([n.median(),f.median()],[0,NEAR],[NEAR,XMAX],colors='k',lw=1,linestyles=':',label='median, near vs rest')
kl=np.polyfit(np.log1p(S.d_stream_m),S.air,1); pred=np.polyval(kl,np.log1p(S.d_stream_m))
r2=1-((S.air-pred)**2).sum()/((S.air-S.air.mean())**2).sum(); print('log fit',kl.round(3),'R2',round(r2,2))
xx=np.linspace(0,XMAX,300)
import statsmodels.api as sm
fit=sm.OLS(S.air.values,sm.add_constant(np.log1p(S.d_stream_m.values))).fit()
pr=fit.get_prediction(sm.add_constant(np.log1p(xx))).summary_frame(alpha=0.05)
A.fill_between(xx,pr.mean_ci_lower,pr.mean_ci_upper,color='#c0392b',alpha=.18,lw=0,label='95% CI of fit')
A.plot(xx,pr['mean'],'-',color='#a50f15',lw=2.8,label=f'log fit: {kl[1]:.1f} + {kl[0]:.2f}·ln(1 + d), R² = {r2:.2f}')
A.legend(loc='lower right',fontsize=7.5)
A.set_ylabel('Air temperature (°C)')
A.set_title(f'Air: {f.median()-n.median():.1f} °C cooler within {NEAR} m\n(median of stops, near vs the rest)',fontsize=10); A.grid(alpha=.3)
A=ax[1]; A.axvspan(0,NEAR,color='#2c7bb6',alpha=.35,lw=0,zorder=0); A.axvline(NEAR,color='#2c7bb6',lw=1.5)
e2=np.arange(0,XMAX+1,10); c2=(e2[:-1]+e2[1:])/2; Q=[]
for lo,hi in zip(e2[:-1],e2[1:]):
    k=(d>=lo)&(d<hi); Q.append(np.percentile(t[k],[25,50,75]) if k.sum()>=200 else [np.nan]*3)
Q=np.array(Q)
A.fill_between(c2,Q[:,0],Q[:,2],color='#e67e22',alpha=.25,label='25–75th percentile')
A.plot(c2,Q[:,1],'-',color='#d35400',lw=2,label='median (10 m bins)')
A.axhline(np.median(t),color='k',ls=':',lw=1,label='whole-frame median')
A.set_ylabel('Drone surface temperature (°C)')
A.set_title(f'Surface: {lf-ln:.1f} °C cooler within {NEAR} m\n(all {len(t):,} pixels in the frame)',fontsize=10)
A.set_ylim(35,72); A.legend(loc='upper right',fontsize=8,ncol=1); A.grid(alpha=.3)
for A in ax: A.set_xlim(0,XMAX); A.set_xticks(range(0,XMAX+1,100)); A.set_xlabel('Distance to Jones Falls channel (m)')
fig.suptitle("It's cooler down by the stream: in the air and on the surface",fontsize=13,fontweight='bold')
fig.text(0.01,0.0,f"Blue band = cool zone, within {NEAR} m of the open Jones Falls channel (USGS NHD). Air: handheld YT606 at ~1.6 m, 12:35–13:25 EDT. Surface: calibrated drone LST, 12:18–12:48 EDT, ±~4 °C; pixels beyond 440 m ({100*(d>XMAX).mean():.0f}% of the frame) not shown. July 1 2026. The stream is also the lowest ground, so in the air the stream effect and the elevation effect are the same signal.",fontsize=7.5)
fig.savefig(OUT,dpi=150)
