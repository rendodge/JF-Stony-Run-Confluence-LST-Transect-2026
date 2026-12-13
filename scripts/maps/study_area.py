"""Study-area figure: Baltimore overview + ROI detail on Sentinel-2 true colour (10 m), NHD streams, thermal frame, stops, transect.
Usage: study_area.py <frame_dir> <s2_TCI_url> <NHDFlowline.shp> <NHDWaterbody.shp> <out.png>"""
import sys, json, numpy as np, geopandas as gpd, rasterio, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
from rasterio.windows import from_bounds
from shapely.geometry import box, LineString
FR,TCI,FL,WB,OUT=sys.argv[1:6]
U='EPSG:32618'
fr=gpd.read_file(FR+'/ThermalFrame_JonesFalls_20260701.shp').to_crs(U)
st=gpd.read_file(FR+'/AirTempStops_InThermalFrame_20260701.shp').to_crs(U)
F=json.load(open(FR+'/frame.json')); th=F['theta']; cu,su=np.cos(th),np.sin(th); vm=(F['vmin']+F['vmax'])/2
line=gpd.GeoSeries([LineString([(u*cu-vm*su,u*su+vm*cu) for u in (F['umin'],F['umax'])])],crs=F['crs']).to_crs(U)
cx,cy=fr.geometry[0].centroid.coords[0]
fl=gpd.read_file(FL,bbox=tuple(gpd.GeoSeries([box(cx-9000,cy-11000,cx+9000,cy+6000)],crs=U).to_crs(4269).total_bounds)).to_crs(U)
wb=gpd.read_file(WB,bbox=tuple(gpd.GeoSeries([box(cx-9000,cy-11000,cx+9000,cy+6000)],crs=U).to_crs(4269).total_bounds)).to_crs(U)
def img(b):
    with rasterio.open(TCI) as s:
        w=from_bounds(*b,s.transform); a=s.read([1,2,3],window=w,boundless=True)
    a=np.moveaxis(a,0,-1).astype(float); lo,hi=np.percentile(a,[1,99.3]); return np.clip((a-lo)/(hi-lo),0,1)**0.85
def deco(ax,b,bar,unit='km'):
    x0,y0=b[0]+(b[2]-b[0])*0.04,b[1]+(b[3]-b[1])*0.05; h=(b[3]-b[1])*0.012
    ax.add_patch(plt.Rectangle((x0,y0),bar/2,h,fc='k',ec='w',lw=0.6)); ax.add_patch(plt.Rectangle((x0+bar/2,y0),bar/2,h,fc='w',ec='k',lw=0.6))
    f=1000 if unit=='km' else 1
    for d in (0,bar/2,bar): ax.text(x0+d,y0+h*2.2,f'{d/f:g}',ha='center',fontsize=8,color='w',path_effects=[pe.withStroke(linewidth=2,foreground='k')])
    ax.text(x0+bar*1.06,y0,unit,fontsize=8,color='w',path_effects=[pe.withStroke(linewidth=2,foreground='k')])
    nx,ny=b[2]-(b[2]-b[0])*0.06,b[3]-(b[3]-b[1])*0.16; L=(b[3]-b[1])*0.07
    ax.annotate('',xy=(nx,ny+L),xytext=(nx,ny),arrowprops=dict(arrowstyle='-|>,head_width=0.45,head_length=0.9',color='w',lw=2.5))
    ax.text(nx,ny+L*1.35,'N',ha='center',fontsize=12,fontweight='bold',color='w',path_effects=[pe.withStroke(linewidth=2.5,foreground='k')])
    ax.set_xlim(b[0],b[2]); ax.set_ylim(b[1],b[3]); ax.set_xticks([]); ax.set_yticks([])
fig,(a1,a2)=plt.subplots(1,2,figsize=(14,7.2),gridspec_kw=dict(width_ratios=[1,1.15],wspace=0.04))
B1=(cx-8000,cy-10500,cx+8000,cy+5000)
a1.imshow(img(B1),extent=[B1[0],B1[2],B1[1],B1[3]])
big=fl[fl.gnis_name.isin(['Jones Falls','Stony Run','Patapsco River','Gwynns Falls','Herring Run'])] if 'gnis_name' in fl else fl
fl.plot(ax=a1,color='#7fd3ff',lw=0.5,alpha=0.7); big.plot(ax=a1,color='#33b5ff',lw=1.6)
jf=fl[fl.get('gnis_name','')=='Jones Falls']; jf.plot(ax=a1,color='#00e5ff',lw=2.4)
B2=(cx-850,cy-650,cx+850,cy+650)
a1.add_patch(plt.Rectangle((B2[0],B2[1]),B2[2]-B2[0],B2[3]-B2[1],fill=False,ec='#ffdd00',lw=2))
for t,xy in [('Study area',(B2[2]+150,B2[3]+100))]:
    a1.text(*xy,t,color='#ffdd00',fontsize=10,fontweight='bold',path_effects=[pe.withStroke(linewidth=2.5,foreground='k')])
if len(jf): 
    g=jf.geometry.union_all() if hasattr(jf.geometry,'union_all') else jf.unary_union; p=g.interpolate(0.35,normalized=True)
    a1.text(p.x+250,p.y,'Jones Falls',color='#00e5ff',fontsize=9,style='italic',path_effects=[pe.withStroke(linewidth=2.5,foreground='k')])
a1.set_xlabel('');a1.set_ylabel('');a2.set_xlabel('');a2.set_ylabel('');a1.set_title('A  Baltimore, Maryland',loc='left',fontsize=12,fontweight='bold'); deco(a1,B1,4000)
a2.imshow(img(B2),extent=[B2[0],B2[2],B2[1],B2[3]],interpolation='lanczos')
wb.plot(ax=a2,facecolor='none',edgecolor='#7fd3ff',lw=0.8); fl.plot(ax=a2,color='#00e5ff',lw=1.6)
fr.boundary.plot(ax=a2,color='#ffdd00',lw=2.2); line.plot(ax=a2,color='#ff3b30',lw=1.8,ls='--')
st.plot(ax=a2,color='#ff3b30',edgecolor='w',markersize=77,lw=0.8,zorder=5)
for x,y,s in zip(st.geometry.x,st.geometry.y,st.stop): a2.text(x+18,y+12,str(s),fontsize=7,color='w',path_effects=[pe.withStroke(linewidth=2,foreground='k')])
for name in ['Jones Falls','Stony Run']:
    seg=fl[fl.get('gnis_name','')==name].clip(box(*B2))
    if len(seg):
        g=seg.geometry.union_all() if hasattr(seg.geometry,'union_all') else seg.unary_union; p=g.interpolate(0.25,normalized=True)
        a2.text(p.x+30,p.y,name,color='#00e5ff',fontsize=9,style='italic',path_effects=[pe.withStroke(linewidth=2.5,foreground='k')])
a2.set_title('B  Study area: thermal-mosaic frame, 21 air-temp stops, transect',loc='left',fontsize=12,fontweight='bold'); deco(a2,B2,400,'m')
fig.text(0.01,0.1,"Imagery: Copernicus Sentinel-2 L2A true colour, 31 May 2026, 10 m (ESA; via Element 84 / AWS Open Data). Streams & water bodies: USGS NHD (HU8 02060003). "
         "Frame = thermal mosaic footprint (thermal imaging: Katie O'Meara). Stops: R. Dodge, July 1 2026. UTM 18N.",fontsize=7.5)
for a in (a1,a2): a.set_xlabel(''); a.set_ylabel('')
fig.savefig(OUT,dpi=170,bbox_inches='tight')
