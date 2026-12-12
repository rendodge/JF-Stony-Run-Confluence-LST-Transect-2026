import sys,json,numpy as np,rasterio,pandas as pd
from rasterio.enums import Resampling
O=sys.argv[1]; c=json.load(open('/tmp/work/cal.json')); a,b=c['a'],c['b']
src=rasterio.open(O+"/thermal_mosaic_20260701_gray_clipped_MDstateplane_ftUS.tif"); F=3
g=src.read(1,out_shape=(src.height//F,src.width//F),resampling=Resampling.average).astype(float)
m=src.read(1,out_shape=(src.height//F,src.width//F),resampling=Resampling.nearest)
T=a+b*g; out=np.where(m>0,np.round(T*10),-9999).astype('int16')
tr=src.transform*rasterio.Affine.scale(src.width/g.shape[1],src.height/g.shape[0])
p=dict(driver='GTiff',dtype='int16',count=1,width=g.shape[1],height=g.shape[0],crs=src.crs,transform=tr,nodata=-9999,compress='zstd',zstd_level=19,predictor=2,tiled=True)
with rasterio.open(O+"/thermal_mosaic_20260701_surfaceTemp_dC_x10_MDstateplane_ftUS.tif","w",**p) as o:
    o.write(out,1); o.set_band_description(1,'surface temperature, degrees C x 10')
    o.update_tags(units='deci-degrees C (divide by 10)',calibration=f'T_C = {a:.2f} + {b:.4f} * gray, fitted to 16 DJI M3T R-JPEGs decoded with DJI Thermal SDK v1.4 (emissivity 0.95, distance 25 m, RH 50%, reflected 36 C)',
      accuracy=f'pixel RMSE {c["rmse"]:.1f} C; per-image bias SD ~4 C', thermal_imaging="Katie O'Meara, DJI Mavic 3 Thermal, 2026-07-01 12:18-12:48 EDT")
t=pd.read_csv(O+"/stops_air_vs_thermal_20260701.csv")
for k in ('2m','5m'):
    t[f'surface_C_{k}']=(a+b*t[f'dn_mean_{k}']).round(1)
t.to_csv(O+"/stops_air_vs_thermal_20260701.csv",index=False)
ok=t[t.in_mosaic]; d=ok['surface_C_5m']-ok['Avg Temperature (C)']
print(ok[['stop','Avg Temperature (C)','surface_C_5m','Sun or Shade (most likely)','Land Surface (most likely)']].to_string())
print('surface-air mean',d.mean().round(1),'range',d.min().round(1),d.max().round(1))
print(ok.groupby('Sun or Shade (most likely)')[['surface_C_5m','Avg Temperature (C)']].mean().round(1))
