# Standalone thermal map (°C) + 1 m web/GIS-friendly GeoTIFF. Usage: thermal_map.py <surfaceTemp_dC_x10.tif> <boundary.shp> <stops.csv> <outdir>
import sys, numpy as np, rasterio, geopandas as gpd, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from rasterio.enums import Resampling
src,shp,csv,out=sys.argv[1:5]
r=rasterio.open(src); F=6
a=r.read(1,out_shape=(r.height//F,r.width//F),resampling=Resampling.nearest).astype(float); a[a==-9999]=np.nan
tr=r.transform*rasterio.Affine.scale(r.width/a.shape[1],r.height/a.shape[0])
o=np.where(np.isnan(a),-9999,a).astype('int16')
p=dict(driver='GTiff',dtype='int16',count=1,width=o.shape[1],height=o.shape[0],crs=r.crs,transform=tr,nodata=-9999,compress='deflate',predictor=2,tiled=True)
with rasterio.open(out+'/thermal_surfaceTemp_20260701_1m_dCx10_EPSG6488.tif','w',**p) as d:
    d.write(o,1); d.update_tags(**r.tags()); d.update_tags(units='deci-degrees C (divide by 10)',resolution='~1 m (6x downsampled)',credit="Thermal imaging: Katie O'Meara")
a=a/10; ext=[tr.c,tr.c+tr.a*a.shape[1],tr.f+tr.e*a.shape[0],tr.f]
b=gpd.read_file(shp).to_crs(r.crs); t=pd.read_csv(csv)
pts=gpd.GeoDataFrame(t,geometry=gpd.points_from_xy(-t['Avg GPS Longitude (W)'].abs(),t['Avg GPS Latitude (N)']),crs=4326).to_crs(r.crs)
fig,ax=plt.subplots(figsize=(10,9))
im=ax.imshow(a,extent=ext,cmap='inferno',vmin=30,vmax=70)
b.boundary.plot(ax=ax,color='#4aa3ff',lw=1.2)
ax.scatter(pts.geometry.x,pts.geometry.y,s=30,facecolor='none',edgecolor='#00e5ff',lw=1.3)
for x,y,s in zip(pts.geometry.x,pts.geometry.y,pts.stop): ax.annotate(str(s),(x,y),xytext=(3,3),textcoords='offset points',fontsize=7,color='#00e5ff',path_effects=[pe.withStroke(linewidth=2,foreground='k')])
xmin,ymin,xmax,ymax=b.total_bounds; ax.set_xlim(xmin-100,xmax+100); ax.set_ylim(ymin-100,ymax+100)
ax.set_facecolor('#e6e6e6'); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(''); ax.set_ylabel('')
x0=xmin+50; y0=ymin; ax.plot([x0,x0+328.084],[y0,y0],'k',lw=3); ax.text(x0+164,y0+25,'100 m',ha='center',fontsize=8)
ax.annotate('N',xy=(xmax-40,ymax+60),xytext=(xmax-40,ymax-120),ha='center',va='top',fontsize=12,fontweight='bold',arrowprops=dict(arrowstyle='simple',color='k'))
plt.colorbar(im,ax=ax,fraction=0.04,label='Land surface temperature (°C)')
ax.set_title('Land surface temperature, July 1 2026, 12:18–12:48 EDT\nDruid Lake – Reservoir Hill – Jones Falls, Baltimore (cyan circles = air-temp walk stops)',fontsize=10)
fig.text(0.01,0.012,"Thermal imaging: Katie O'Meara (DJI Mavic 3 Thermal). Orthomosaic °C calibrated from radiometric images (±~4 °C; hot roofs >60 °C underestimated). Analysis: R. Dodge.",fontsize=7.5)
plt.tight_layout(rect=(0,0.03,1,1)); plt.savefig(out+'/thermal_map_LST_20260701_credit_OMeara.png',dpi=150)
