import sys, geopandas as gpd, pandas as pd, rasterio, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from rasterio.enums import Resampling
U,O=sys.argv[1:3]
r=rasterio.open(O+"/thermal_mosaic_20260701_surfaceTemp_dC_x10_MDstateplane_ftUS.tif")
f=4; a=r.read(1,out_shape=(r.height//f,r.width//f),resampling=Resampling.nearest).astype(float)
m=r.read(1,out_shape=(r.height//f,r.width//f),resampling=Resampling.nearest)
a[m==-9999]=np.nan; a=a/10
ext=[r.bounds.left,r.bounds.right,r.bounds.bottom,r.bounds.top]
b=gpd.read_file(U+"/AirTemps_Boundary_JonesFalls_07012026/AirTemps_Boundary_JonesFalls_07012026.shp").to_crs(r.crs)
t=pd.read_csv(O+"/stops_air_vs_thermal_20260701.csv")
p=gpd.GeoDataFrame(t,geometry=gpd.points_from_xy(-t['Avg GPS Longitude (W)'].abs(),t['Avg GPS Latitude (N)']),crs=4326).to_crs(r.crs)
fig,(ax,ax2)=plt.subplots(1,2,figsize=(15,7.5),gridspec_kw={'width_ratios':[1.6,1]})
im=ax.imshow(a,extent=ext,cmap='inferno',vmin=30,vmax=70)
b.boundary.plot(ax=ax,color='#4aa3ff',lw=1.5)
sc=ax.scatter(p.geometry.x,p.geometry.y,c=p['Avg Temperature (C)'],cmap='coolwarm',s=70,edgecolor=np.where(p.in_mosaic,'white','#888'),linewidth=1.2,vmin=33,vmax=39.5,zorder=5)
for x,y,s in zip(p.geometry.x,p.geometry.y,p.stop): ax.annotate(str(s),(x,y),xytext=(4,4),textcoords='offset points',fontsize=7,color='white' if True else 'k')
ax.set_facecolor('#d9d9d9'); ax.set_xticks([]); ax.set_yticks([])
xmin,ymin,xmax,ymax=b.total_bounds; pad=150; ax.set_xlim(xmin-pad,xmax+pad); ax.set_ylim(ymin-pad,ymax+pad)
plt.colorbar(im,ax=ax,orientation='horizontal',fraction=0.04,pad=0.02,label='Surface temperature (°C, calibrated from R-JPEGs; ±~4 °C)')
plt.colorbar(sc,ax=ax,fraction=0.035,pad=0.02,label='Air temperature at stop (°C)')
ax.set_title("July 1 2026 drone thermal mosaic (12:18–12:48 EDT) and air-temp walk stops (12:23–13:25)\nBlue line = study boundary. 21 of 39 stops fall on the mosaic.",fontsize=10)
ok=t[t.in_mosaic]
col=np.where(ok['Sun or Shade (most likely)'].str.startswith('Sun'),'#e8a33d','#3d6fe8')
ax2.scatter(ok.surface_C_5m,ok['Avg Temperature (C)'],c=col,s=55,edgecolor='k')
for _,s in ok.iterrows(): ax2.annotate(str(s.stop),(s.surface_C_5m,s['Avg Temperature (C)']),xytext=(3,3),textcoords='offset points',fontsize=7)
xs=np.array([ok.surface_C_5m.min(),ok.surface_C_5m.max()]); bb,aa=np.polyfit(ok.surface_C_5m,ok['Avg Temperature (C)'],1)
ax2.plot(xs,aa+bb*xs,color='gray',lw=1,ls='--',label=f'Least-squares fit: slope {bb:.2f} °C/°C (n.s.)')
for lab,cc_,mk in (('Sun','#e8a33d','D'),('Shade','#3d6fe8','D')):
    sel=ok[ok['Sun or Shade (most likely)'].str.startswith(lab)]
    ax2.scatter(sel.surface_C_5m.mean(),sel['Avg Temperature (C)'].mean(),marker='D',s=140,c=cc_,edgecolor='k',lw=1.5,zorder=6,label=f'{lab} mean (n={len(sel)})')
ax2.legend(fontsize=8,loc='lower right'); ax2.set_xlabel('Drone surface temperature, 5 m mean around stop (°C)'); ax2.set_ylabel('Air temperature (°C)')
ax2.set_title('Surface vs air: Spearman ρ = 0.22, n = 21 (n.s.)\norange = sun, blue = shade; diamonds = group means',fontsize=10)
fig.text(0.01,0.01,"Thermal imaging: Katie O'Meara (DJI Mavic 3 Thermal). Air temps: R. Dodge, handheld YT606. Mosaic °C = 29.6 + 0.175 × gray, fitted to 16 radiometric images (DJI Thermal SDK).",fontsize=8)
plt.tight_layout(); plt.savefig(O+"/map_thermal_mosaic_air_temp_stops_20260701_v2.png",dpi=170)
