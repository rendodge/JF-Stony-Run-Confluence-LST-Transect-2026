"""Four simple side views across the Jones Falls valley (frame long axis, WSW->ENE), each over the 1 m elevation profile:
LST only, air temp only, land cover along the transect, model-predicted air temp.
Usage: section_panels.py <frame_dir> <dem1,dem2> <lulc.tif> <lst_dCx10.tif> <model_split_results.csv> <outdir_fig> <outdir_data>"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd, rasterio, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
from matplotlib.patches import Patch
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from scipy.signal import fftconvolve
FR,DEMS,LC,LSTF,MR,OF,OD=sys.argv[1],sys.argv[2].split(','),*sys.argv[3:8]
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
lc=warp(LC,Resampling.nearest,0); lst=warp(LSTF,Resampling.bilinear,-9999)*0.1; lst5=fmean(lst,5)
can=fmean(np.where(np.isnan(lc),np.nan,np.isin(lc,[23,24,25,26,40,41,53,54]).astype(float)),50)
co=dict(kv.split('=') for kv in pd.read_csv(MR).set_index('model').loc['LST+elev+canopy50','full_fit_coefs'].split('; ')); co={k:float(v) for k,v in co.items()}
P=co['int']+co['lst5']*lst5+co['elev']*dem+co['canopy50']*can
# transect geometry
Fu0,Fu1=(fr['umin']-u0)*FT,(fr['umax']-u0)*FT; Fv0,Fv1=(fr['vmin']-v0)*FT,(fr['vmax']-v0)*FT
xs=np.arange(int(np.ceil(Fu0)),int(Fu1)); dist=xs-Fu0
rows=np.arange(int(H-Fv1)+1,int(H-Fv0)); cl=int(H-(Fv0+Fv1)/2)
band=dem[rows][:,xs]; p5,p95=np.nanpercentile(band,[5,95],axis=0); prof=dem[cl,xs]
def tf(x,y): u=x*cu+y*su; v=-x*su+y*cu; return (u-u0)*FT,(v-v0)*FT
st=gpd.read_file(FR+'/AirTempStops_InThermalFrame_20260701.shp').to_crs(crs)
sx,sy=tf(st.geometry.x.values,st.geometry.y.values)
inv=~A; cc,rr=zip(*[inv*(x,y) for x,y in zip(st.geometry.x,st.geometry.y)]); rr=np.floor(rr).astype(int); cc=np.floor(cc).astype(int)
import os as _o
_OVF=_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..','..','data','derived','stop_overrides.csv')
OVR=pd.read_csv(_OVF).set_index('stop_orig') if _o.path.exists(_OVF) else None   # bridge-deck stops: DEM/land cover replaced (see file)
D=pd.DataFrame({'stop':st.stop.astype(int),'stop_orig':st.stop_orig.astype(int),'dist':sx-Fu0,'air':st.air_C,'lst5':lst5[rr,cc],'pred':P[rr,cc]})
if OVR is not None:   # bridge stops: predict from deck elevation, no canopy
    for so,o in OVR.iterrows():
        m=D.stop_orig==so; D.loc[m,'pred']=co['int']+co['lst5']*D.loc[m,'lst5']+co['elev']*o.elev_m+co['canopy50']*o.canopy_frac
D=D.sort_values('dist').reset_index(drop=True)

ma=lambda s:s.rolling(5,center=True,min_periods=3).mean()
D['air_ma5']=ma(D.air); D['lst_ma5']=ma(D.lst5); D['pred_ma5']=ma(D.pred)
sm=lambda a,w=25:pd.Series(a).rolling(w,center=True,min_periods=w//2).mean().values
FOOT="Elevation: USGS 3DEP 1 m DEM. Transect = long axis of the thermal-mosaic frame (rotated 31°); stops projected perpendicularly onto it."
def base(title,right_label,rcol):
    fig=plt.figure(figsize=(13,7.6)); ax=fig.add_axes([0.08,0.44,0.80,0.50])
    ylo=np.nanmin(band)-2
    ax.fill_between(dist,prof,ylo,color='0.9',lw=0,label='Ground (elevation along transect)')
    ax.plot(dist,prof,c='#4a3520',lw=1.8)
    ax.set_ylabel('Elevation (m, NAVD88)'); ax.set_xlabel('Distance along transect (m), WSW → ENE'); ax.set_xlim(0,dist.max())
    ax.set_ylim(ylo,np.nanmax(band)+2)
    ax.annotate('Jones Falls',(dist[np.nanargmin(prof)],np.nanmin(prof)),xytext=(0,-14),textcoords='offset points',ha='center',fontsize=8,style='italic')
    ax.set_title(title,loc='left',fontsize=12,fontweight='bold')
    if right_label is None: return fig,ax,None
    a2=ax.twinx(); a2.set_ylabel(right_label,color=rcol); a2.tick_params(axis='y',colors=rcol); return fig,ax,a2
def lab(a2,yv):
    for x,y,s in zip(D.dist,yv,D.stop): a2.annotate(str(s),(x,y),xytext=(4,4),textcoords='offset points',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
def fin(fig,ax,a2,name,foot):
    h,l=ax.get_legend_handles_labels()
    if a2 is not None: h2,l2=a2.get_legend_handles_labels(); h+=h2; l+=l2
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(0.48,0.27),ncol=2,fontsize=8,frameon=False)
    fig.text(0.01,0.0,foot,fontsize=7,va='bottom'); fig.savefig(OF+'/'+name,dpi=170,bbox_inches='tight'); plt.close(fig)
# 1 LST
fig,ax,a2=base('Surface temperature (drone LST) across the valley','Land surface temperature (°C)','#d95f02')
lmed=np.nanmedian(lst[rows][:,xs],axis=0)
a2.plot(dist,sm(lmed),c='#d95f02',lw=1.6,label='LST, median across frame (25 m mean)')
a2.scatter(D.dist,D.lst5,marker='D',s=36,c='#d95f02',edgecolor='k',lw=0.6,zorder=5,label='LST at stop (5 m mean)')
a2.plot(D.dist,D.lst_ma5,c='#7f2704',lw=2,ls='--',label='LST at stops, 5-stop moving average'); lab(a2,D.lst5)
fin(fig,ax,a2,'section_LST_20260701.png',FOOT+" LST: thermal imaging by Katie O'Meara, 12:18–12:48 EDT, calibrated to °C (±~4 °C).")
# 2 air
fig,ax,a2=base('Air temperature across the valley','Air temperature (°C)','#d7301f')
a2.scatter(D.dist,D.air,s=60,c='#d7301f',edgecolor='k',zorder=5,label='Air temp at stop')
a2.plot(D.dist,D.air_ma5,c='#d7301f',lw=2.4,label='5-stop moving average'); lab(a2,D.air)
a2.set_ylim(D.air.min()-0.8,D.air.max()+0.8)
fin(fig,ax,a2,'section_airtemp_20260701.png',FOOT+" Air temp: R. Dodge, handheld, 12:23–13:25 EDT (walk time treated as negligible).")
# 3 land cover
groups=[('Water',[10,11,12,13,14],'#2c7bb6'),('Tree canopy',[26,40,41,53,54],'#1b7837'),('Tree canopy over impervious',[23,24,25],'#7fbf7b'),
        ('Turf / low veg / shrub',[27,34,35,37,38,43,44,46,51,52,61],'#d9f0a3'),('Barren / other pervious',[15,28,36,42,45,50,60],'#f6e8c3'),
        ('Structures',[21],'#d7301f'),('Roads',[20],'#252525'),('Other impervious',[22,32],'#969696')]
C=lc[rows][:,xs]; valid=(~np.isnan(C)&(C>0)).sum(0).astype(float)
fr_=np.array([sm(np.isin(C,v).sum(0)/np.maximum(valid,1),10) for _,v,_ in groups])
fig=plt.figure(figsize=(13,10.5)); ax=fig.add_axes([0.08,0.63,0.84,0.32]); lx=fig.add_axes([0.08,0.36,0.84,0.22],sharex=ax)
ylo=np.nanmin(band)-2; ax.fill_between(dist,prof,ylo,color='0.9',lw=0); ax.plot(dist,prof,c='#4a3520',lw=1.8); ax.set_ylim(ylo,np.nanmax(band)+2)
ax.set_ylabel('Elevation (m)'); ax.set_xlim(0,dist.max()); ax.tick_params(labelbottom=False)
ax.set_title('Land cover across the valley',loc='left',fontsize=12,fontweight='bold')
ax.annotate('Jones Falls',(dist[np.nanargmin(prof)],np.nanmin(prof)),xytext=(0,-14),textcoords='offset points',ha='center',fontsize=8,style='italic')
lx.stackplot(dist,fr_*100,colors=[g[2] for g in groups],lw=0); lx.set_ylim(0,100); lx.set_ylabel('% of frame width')
lx.set_xlabel('Distance along transect (m), WSW → ENE')
lx.legend(handles=[Patch(fc=g[2],ec='k',lw=0.4,label=g[0]) for g in groups],loc='upper center',bbox_to_anchor=(0.5,-0.42),ncol=3,fontsize=8,frameon=False)
fig.text(0.01,0.0,FOOT+' Lower panel: share of each class across the full frame width at each distance (10 m mean). Land cover: CBP 1 m LULC 2021/22.',fontsize=7,va='bottom')
fig.savefig(OF+'/section_landcover_20260701.png',dpi=170,bbox_inches='tight'); plt.close(fig)
# 4 predicted
fig,ax,a2=base('Model-predicted air temperature across the valley (exploratory)','Predicted air temperature (°C)','#6a3d9a')
pb=P[rows][:,xs]; q25,q50,q75=np.nanpercentile(pb,[25,50,75],axis=0)
a2.fill_between(dist,sm(q25),sm(q75),color='#6a3d9a',alpha=0.18,lw=0,label='Predicted, 25–75th pct across frame')
a2.plot(dist,sm(q50),c='#6a3d9a',lw=2,label='Predicted, median across frame (25 m mean)')
a2.scatter(D.dist,D.pred,s=40,c='#6a3d9a',edgecolor='k',zorder=5,label='Predicted at stop')
lab(a2,D.pred); a2.set_ylim(min(np.nanmin(sm(q25)),D.pred.min())-0.5,max(np.nanmax(sm(q75)),D.pred.max())+0.5)
fin(fig,ax,a2,'section_predicted_airtemp_20260701.png',FOOT+f" Model: air = {co['int']:.1f} + {co['lst5']:.3f}·LST + {co['elev']:.3f}·elev − {abs(co['canopy50']):.2f}·canopy50 (fit on 21 stops; same model as the predicted map).")
D.round(3).to_csv(OD+'/section_panels_stops.csv',index=False); print(D.round(2).to_string())
