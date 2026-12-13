"""(1) Air-temp models: 1 m elevation + full CBP land-cover class fractions (50 m disk).
(2) Valley cross-section: elevation profile along the frame's long axis (across the Jones Falls valley)
    with all 21 in-frame stops projected onto it, air temp + 5-stop moving average on a twin axis.
    LST (drone thermal, calibrated) is added on the air-temp axis, shifted by the mean LST-air offset at the stops.
Usage: landcover_classes_and_section.py <frame_dir> <dem1,dem2> <lulc.tif> <outdir_data> <outdir_fig> <lst_dCx10.tif>"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd, rasterio, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from scipy.signal import fftconvolve
FR,DEMS,LC,OD,OF,LSTF=sys.argv[1],sys.argv[2].split(','),sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6]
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
dem=None
for d in DEMS:
    z=warp(d,Resampling.bilinear); dem=z if dem is None else np.where(np.isnan(dem),z,dem)
lc=warp(LC,Resampling.nearest,0)
lst=warp(LSTF,Resampling.bilinear,-9999)*0.1; lst5=fmean(lst,5)
GR={'canopy':[23,24,25,26,40,41,53,54],'impervious':[20,21,22,32],'turf_lowveg':[27,34,35,37,38,43,44,46,51,52,61],'water':[10,11,12,13,14]}
F={k:fmean(np.where(np.isnan(lc),np.nan,np.isin(lc,v).astype(float)),50) for k,v in GR.items()}
st=gpd.read_file(FR+'/AirTempStops_InThermalFrame_20260701.shp').to_crs(crs)
inv=~A; cc,rr=zip(*[inv*(x,y) for x,y in zip(st.geometry.x,st.geometry.y)]); rr=np.floor(rr).astype(int); cc=np.floor(cc).astype(int)
import os as _o
_OVF=_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..','..','data','derived','stop_overrides.csv')
OVR=pd.read_csv(_OVF).set_index('stop_orig') if _o.path.exists(_OVF) else None   # bridge-deck stops: DEM/land cover replaced (see file)
D=pd.DataFrame({'stop':st.stop.astype(int),'stop_orig':st.stop_orig.astype(int),'air':st.air_C,'rh':st.rh_pct,'elev':dem[rr,cc],'lst5':lst5[rr,cc],**{k+'50':F[k][rr,cc] for k in GR}})
if OVR is not None:
    for so,o in OVR.iterrows():
        m=D.stop_orig==so; D.loc[m,['elev','canopy50','impervious50','water50','turf_lowveg50']]=[o.elev_m,o.canopy_frac,o.imperv_frac,o.water_frac,o.lowveg_frac]

# ---------- (1) models ----------
y=D.air.values; n=len(y)
def fit(X,y): return np.linalg.lstsq(np.c_[np.ones(len(X)),X],y,rcond=None)[0]
def pr(b,X): return np.c_[np.ones(len(X)),X]@b
def rm(a,b): return float(np.sqrt(np.mean((a-b)**2)))
S={'elev':['elev'],'elev+canopy':['elev','canopy50'],'elev+impervious':['elev','impervious50'],'elev+turf/low veg':['elev','turf_lowveg50'],
   'elev+water':['elev','water50'],'elev+canopy+impervious':['elev','canopy50','impervious50'],
   'elev+canopy+impervious+water (all LC; turf = reference)':['elev','canopy50','impervious50','water50'],
   'all LC, no elevation':['canopy50','impervious50','water50'],'canopy':['canopy50'],'impervious':['impervious50'],'null (mean)':[]}
R=[]
for nm,c in S.items():
    X=D[c].values if c else np.zeros((n,0)); rs=np.random.default_rng(0); e=[]; w=0
    for _ in range(2000):
        i=rs.permutation(n); t,s=i[:7],i[7:]; e0=rm(y[t],np.full(7,y[s].mean()))
        ee=rm(y[t],pr(fit(X[s],y[s]),X[t])) if c else e0; e.append(ee); w+=ee<e0
    loo=[y[k]-(pr(fit(X[np.arange(n)!=k],y[np.arange(n)!=k]),X[[k]])[0]) for k in range(n)] if c else [y[k]-np.delete(y,k).mean() for k in range(n)]
    b=fit(X,y); r2=1-np.sum((y-pr(b,X))**2)/np.sum((y-y.mean())**2)
    R.append(dict(model=nm,k=len(c),R2_full=round(r2,2),repeated_median_RMSE=round(np.median(e),2),repeated_IQR=f'{np.percentile(e,25):.2f}–{np.percentile(e,75):.2f}',
                  pct_splits_beating_null=round(100*w/2000) if c else None,LOOCV_RMSE=round(rm(np.array(loo),0),2),
                  coefs='; '.join(f'{a}={v:.3f}' for a,v in zip(['int']+c,b))))
R=pd.DataFrame(R); R.to_csv(OD+'/model_landcover_classes_results.csv',index=False)
pd.set_option('display.width',260,'display.max_colwidth',90); print(R.to_string())
print(D[[c for c in D if c.endswith('50')]+['elev']].corr().round(2))
# ---------- (2) cross-section ----------
Fu0,Fu1=(fr['umin']-u0)*FT,(fr['umax']-u0)*FT   # frame extent in grid metres (x)
Fv0,Fv1=(fr['vmin']-v0)*FT,(fr['vmax']-v0)*FT   # (y, from bottom)
xs=np.arange(int(np.ceil(Fu0)),int(Fu1)); dist=xs-Fu0
rows_in=np.arange(int(H-Fv1)+1,int(H-Fv0))       # grid rows inside the frame
band=dem[rows_in][:,xs]
cl_row=int(H-(Fv0+Fv1)/2); prof=dem[cl_row,xs]
p5,p50,p95=np.nanpercentile(band,[5,50,95],axis=0)
lband=lst[rows_in][:,xs]; lmed=np.nanmedian(lband,axis=0)
lsm=pd.Series(lmed).rolling(25,center=True,min_periods=10).mean().values   # 25 m running mean of across-frame median LST
def tf(x,yy): u=x*cu+yy*su; v=-x*su+yy*cu; return (u-u0)*FT,(v-v0)*FT
sx,sy=tf(st.geometry.x.values,st.geometry.y.values)
D['dist_m']=sx-Fu0; D['offset_from_line_m']=sy-(Fv0+Fv1)/2
D=D.sort_values('dist_m').reset_index(drop=True)
D['air_ma5']=D.air.rolling(5,center=True,min_periods=3).mean()
OFF=float((D.lst5-D.air).mean()); D['lst_norm']=D.lst5-OFF; D['lst_norm_ma5']=D.lst_norm.rolling(5,center=True,min_periods=3).mean()
print('LST-air offset',round(OFF,2),'r(lst,air)',round(D.lst5.corr(D.air),2))
D.round(3).to_csv(OD+'/cross_section_stops.csv',index=False)
fig=plt.figure(figsize=(13,6.4)); ax=fig.add_axes([0.06,0.12,0.86,0.62])
ax.fill_between(dist,p5,p95,color='#c9b79c',alpha=0.45,lw=0,label='Elevation across frame width (5–95th pct)')
ax.plot(dist,p50,c='#8c6d46',lw=1,ls='--',label='Median elevation across frame')
ax.plot(dist,prof,c='#4a3520',lw=2,label='Elevation along transect line')
ax.scatter(D.dist_m,D.elev,marker='v',s=30,c='#4a3520',zorder=4,label='Ground elevation at stop')
ax.set_ylabel('Elevation (m, NAVD88)'); ax.set_xlabel('Distance along transect (m), WSW → ENE'); ax.set_xlim(0,dist.max())
ax2=ax.twinx()
sc=ax2.scatter(D.dist_m,D.air,c=D.rh,cmap='viridis_r',s=70,edgecolor='k',zorder=6,label='Air temp at stop')
ax2.plot(D.dist_m,D.air_ma5,c='#d7301f',lw=2.4,zorder=5,label='Air temp, 5-stop moving average')
ax2.plot(dist,lsm-OFF,c='#f08c00',lw=1.3,alpha=0.85,zorder=3,label=f'LST along transect (median across frame, 25 m mean) − {OFF:.1f} °C')
ax2.scatter(D.dist_m,D.lst_norm,marker='D',s=34,facecolor='none',edgecolor='#f08c00',lw=1.4,zorder=6,label=f'LST at stop (5 m mean) − {OFF:.1f} °C')
ax2.plot(D.dist_m,D.lst_norm_ma5,c='#f08c00',lw=2.2,ls='--',zorder=5,label='LST at stops, 5-stop moving average (normalized)')
for a,b,s in zip(D.dist_m,D.air,D.stop): ax2.annotate(str(s),(a,b),xytext=(4,5),textcoords='offset points',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
ax2.set_ylabel(f'Air temperature (°C)  |  LST − {OFF:.1f} °C',color='#d7301f'); ax2.tick_params(axis='y',colors='#d7301f')
lo,hi=np.nanmin(band),np.nanmax(band); ax.set_ylim(lo-2,hi+2)
lo2=min(D.air.min(),np.nanpercentile(lsm-OFF,2),D.lst_norm.min()); hi2=max(D.air.max(),np.nanpercentile(lsm-OFF,98),D.lst_norm.max()); ax2.set_ylim(lo2-0.8,hi2+0.8)
for lab,x in [('Jones Falls',dist[np.nanargmin(prof)])]:
    ax.annotate(lab,(x,np.nanmin(prof)),xytext=(0,-16),textcoords='offset points',ha='center',fontsize=8,style='italic')
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels()
ax.legend(h1+h2,l1+l2,loc='upper center',bbox_to_anchor=(0.5,-0.11),ncol=3,fontsize=7.5,frameon=False)
cb=fig.colorbar(sc,cax=fig.add_axes([0.99,0.12,0.012,0.62])); cb.set_label('RH (%)',fontsize=8)
# inset map
ia=fig.add_axes([0.06,0.78,0.42,0.19])
ls=np.gradient(dem); hs=np.clip(0.6-0.4*ls[1]+0.4*ls[0],0,1)
ia.imshow(hs,cmap='gray',extent=[0,W,0,H]); ia.imshow(dem,cmap='terrain',alpha=0.5,extent=[0,W,0,H])
ia.plot([Fu0,Fu1,Fu1,Fu0,Fu0],[Fv0,Fv0,Fv1,Fv1,Fv0],c='#4aa3ff',lw=1)
ia.plot([Fu0,Fu1],[(Fv0+Fv1)/2]*2,c='#d7301f',lw=2); ia.scatter(sx,sy,s=10,c='cyan',edgecolor='k',lw=0.5,zorder=5)
ia.set_xlim(Fu0-10,Fu1+10); ia.set_ylim(Fv0-10,Fv1+10); ia.set_xticks([]); ia.set_yticks([])
ia.text(Fu0,Fv1+14,'WSW',fontsize=7,ha='center'); ia.text(Fu1,Fv1+14,'ENE',fontsize=7,ha='center')
cx,cy=Fu1-35,Fv1-75; ia.annotate('',xy=(cx+su*45,cy+cu*45),xytext=(cx,cy),arrowprops=dict(arrowstyle='-|>',color='k',lw=1.5)); ia.text(cx+su*58,cy+cu*58,'N',fontsize=8,fontweight='bold',ha='center',va='center')
fig.text(0.52,0.94,'Side view across the Jones Falls valley, July 1 2026',fontsize=13,fontweight='bold')
fig.text(0.52,0.925,'All 21 stops inside the thermal frame are projected perpendicularly\nonto the red transect (the frame\'s long axis, rotated 31°).\n'
         'Shaded band = range of ground elevation across the full frame width.\nDots coloured by relative humidity. Walk time treated as negligible.\nOrange = drone LST shifted down by its mean excess over air at the stops\n(baseline matched to air temp; LST ±~4 °C calibration).',fontsize=8.5,va='top')
fig.text(0.01,-0.09,"Elevation: USGS 3DEP 1 m DEM (MD_4County_D24). Air temp: R. Dodge (handheld), 12:23–13:25 EDT. Frame from thermal mosaic by Katie O'Meara. Moving average: centred 5 stops in distance order.",fontsize=7)
fig.savefig(OF+'/cross_section_valley_elev_airtemp_20260701.png',dpi=170,bbox_inches='tight'); print(D[['stop','dist_m','elev','air','air_ma5','lst5','lst_norm','lst_norm_ma5']].round(1).to_string())
