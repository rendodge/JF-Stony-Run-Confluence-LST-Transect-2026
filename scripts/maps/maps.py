import sys, json, numpy as np, rasterio, geopandas as gpd, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from matplotlib.colors import LightSource
O=sys.argv[1]; therm=sys.argv[2]; dems=sys.argv[3].split(','); lc=sys.argv[4] if len(sys.argv)>4 else None
fr=json.load(open(O+'/frame.json')); th=fr['theta']; crs=CRS.from_wkt(fr['crs'])
FT=0.3048006096; PAD=60  # ft margin
def grid(px_m):
    px=px_m/FT; u0,u1,v0,v1=fr['umin']-PAD,fr['umax']+PAD,fr['vmin']-PAD,fr['vmax']+PAD
    W=int((u1-u0)/px); H=int((v1-v0)/px)
    cu,su=np.cos(th),np.sin(th)
    x0=u0*cu-v1*su; y0=u0*su+v1*cu   # top-left corner (umin,vmax) back to world
    A=rasterio.Affine(px*cu,px*su,x0,px*su,-px*cu,y0)
    return A,W,H,px
def warp(src_path,px_m,res=Resampling.bilinear,band=1,scale=1.0,nod=None,dtype='float32'):
    A,W,H,px=grid(px_m); out=np.full((H,W),np.nan,dtype='float32')
    with rasterio.open(src_path) as s:
        reproject(rasterio.band(s,band),out,src_nodata=nod if nod is not None else s.nodata,dst_transform=A,dst_crs=crs,dst_nodata=np.nan,resampling=res)
    return out*scale,A,W,H,px
def to_frame(gdf):  # world -> frame (u,v) in metres from frame origin
    g=gdf.to_crs(crs); x=g.geometry.x.values; y=g.geometry.y.values
    u=x*np.cos(th)+y*np.sin(th); v=-x*np.sin(th)+y*np.cos(th)
    return (u-(fr['umin']-PAD))*FT,(v-(fr['vmin']-PAD))*FT
rect=gpd.read_file(O+'/ThermalFrame_JonesFalls_20260701.shp')
stops=gpd.read_file(O+'/AirTempStops_InThermalFrame_20260701.shp')
def deco(ax,Wm,Hm,title,credit):
    rx,ry=to_frame(gpd.GeoDataFrame(geometry=gpd.points_from_xy(*np.array(rect.geometry[0].exterior.coords).T),crs=crs))
    ax.plot(rx,ry,color='#4aa3ff',lw=1.3)
    sx,sy=to_frame(stops)
    ax.scatter(sx,sy,s=77,facecolor='none',edgecolor='#00e5ff',lw=2,zorder=5)
    for x,y,s in zip(sx,sy,stops.stop): ax.annotate(str(s),(x,y),xytext=(3,3),textcoords='offset points',fontsize=7,color='#00e5ff',path_effects=[pe.withStroke(linewidth=2,foreground='k')],zorder=6)
    ax.set_xlim(0,Wm); ax.set_ylim(0,Hm); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    # scale bar 100 m
    x0,y0=12,10; ax.add_patch(plt.Rectangle((x0,y0),50,4,fc='k',ec='k')); ax.add_patch(plt.Rectangle((x0+50,y0),50,4,fc='w',ec='k'))
    for d in (0,50,100): ax.text(x0+d,y0+7,f'{d}',ha='center',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
    ax.text(x0+112,y0+1,'m',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
    # north arrow: world north in frame coords = (sin th, cos th)
    nx,ny=np.sin(th),np.cos(th); cx,cy=Wm-30,Hm-35; Lr=20
    ax.annotate('',xy=(cx+nx*Lr,cy+ny*Lr),xytext=(cx-nx*Lr,cy-ny*Lr),arrowprops=dict(arrowstyle='-|>,head_width=0.5,head_length=1',color='k',lw=2.5,path_effects=[pe.withStroke(linewidth=4,foreground='w')]))
    ax.text(cx+nx*(Lr+9),cy+ny*(Lr+9),'N',ha='center',va='center',fontsize=12,fontweight='bold',path_effects=[pe.withStroke(linewidth=3,foreground='w')])
    ax.set_title(title,fontsize=10,pad=18)
    ax.figure.text(0.01,0.015,credit,fontsize=7)
def save(fig,name):
    fig.savefig(O+'/'+name,dpi=170,bbox_inches='tight'); plt.close(fig)
# ---- thermal
T,A,W,H,px=warp(therm,0.5,Resampling.bilinear,scale=0.1,nod=-9999)
Wm,Hm=W*0.5,H*0.5
fig,ax=plt.subplots(figsize=(13,5.6))
im=ax.imshow(T,extent=[0,Wm,0,Hm],cmap='inferno',vmin=30,vmax=70)
ax.set_facecolor('#e6e6e6')
deco(ax,Wm,Hm,'Land surface temperature, July 1 2026, 12:18–12:48 EDT (cyan = air-temp walk stops)',
 "Thermal imaging: Katie O'Meara (DJI Mavic 3 Thermal). °C calibrated from radiometric images (±~4 °C; hot roofs >60 °C underestimated). Frame rotated 31° to the mosaic's long axis. Analysis: R. Dodge.")
plt.colorbar(im,ax=ax,fraction=0.025,pad=0.01,label='Land surface temperature (°C)'); save(fig,'map_rotated_thermal_LST_20260701.png')
# ---- topo
Z=None
for d in dems:
    z,A,W,H,px=warp(d,1.0,Resampling.bilinear)
    Z=z if Z is None else np.where(np.isnan(Z),z,Z)
Wm,Hm=W*1.0,H*1.0
ls=LightSource(azdeg=315-np.degrees(th),altdeg=45)  # keep illumination from NW in world terms
hs=ls.hillshade(np.nan_to_num(Z,nan=np.nanmean(Z)),vert_exag=2,dx=1,dy=1)
fig,ax=plt.subplots(figsize=(13,5.6))
ax.imshow(hs,extent=[0,Wm,0,Hm],cmap='gray',alpha=1)
im=ax.imshow(Z,extent=[0,Wm,0,Hm],cmap='terrain',alpha=0.55,vmin=np.nanpercentile(Z,1),vmax=np.nanpercentile(Z,99))
yy,xx=np.mgrid[Hm-0.5:0:-1,0.5:Wm:1]
lev2=np.arange(np.floor(np.nanmin(Z)/2)*2,np.nanmax(Z)+2,2)
cs=ax.contour(xx,yy,Z,levels=lev2,colors='k',linewidths=0.3,alpha=0.6)
lev10=lev2[lev2%10==0]; cs2=ax.contour(xx,yy,Z,levels=lev10,colors='k',linewidths=0.9); ax.clabel(cs2,fmt='%d m',fontsize=6)
deco(ax,Wm,Hm,'Topography: USGS 3DEP 1 m lidar DEM, hillshade + 2 m contours (10 m bold)','Elevation: USGS 3DEP 1 m DEM (MD_4County_D24), NAVD88 m. Frame = thermal mosaic footprint (rotated 31°). Map: R. Dodge.')
plt.colorbar(im,ax=ax,fraction=0.025,pad=0.01,label='Elevation (m, NAVD88)'); save(fig,'map_rotated_topo_1m_DEM.png')
np.save(O+'/Z.npy',Z)
# ---- land cover (Chesapeake Bay Program 1 m LULC 2021/22, T3 2024 edition)
if lc:
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    groups=[('Water',[10,11,12,13,14],'#2c7bb6'),
            ('Tree canopy',[26,40,41,53,54],'#1b7837'),
            ('Tree canopy over impervious',[23,24,25],'#7fbf7b'),
            ('Turf / low vegetation / shrub',[27,34,35,37,38,43,44,46,51,52,61],'#d9f0a3'),
            ('Barren / other pervious',[15,28,36,42,45,50,60],'#f6e8c3'),
            ('Structures',[21],'#d7301f'),
            ('Roads',[20],'#252525'),
            ('Other impervious',[22,32],'#969696')]
    C,A,W,H,px=warp(lc,1.0,Resampling.nearest,nod=0)
    G=np.full(C.shape,np.nan)
    for i,(n,vals,col) in enumerate(groups): G[np.isin(C,vals)]=i
    G[np.isnan(G)&~np.isnan(C)&(C>0)]=3
    Wm,Hm=W*1.0,H*1.0
    cmap=ListedColormap([g[2] for g in groups]); norm=BoundaryNorm(np.arange(-0.5,len(groups)),len(groups))
    fig,ax=plt.subplots(figsize=(13,5.6))
    ax.imshow(G,extent=[0,Wm,0,Hm],cmap=cmap,norm=norm,interpolation='nearest')
    deco(ax,Wm,Hm,'Land cover: Chesapeake Bay Program 1 m LULC, 2021/22 (cyan = air-temp walk stops)',
         'Land cover: Chesapeake Bay Program / Chesapeake Conservancy / USGS 1 m LULC (T3 2021/22, 2024 edition), classes grouped. Frame = thermal mosaic footprint (rotated 31°). Map: R. Dodge.')
    ax.legend(handles=[Patch(fc=g[2],ec='k',lw=0.4,label=g[0]) for g in groups],loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8,frameon=False)
    save(fig,'map_rotated_landcover_CBP_2021-22.png')
