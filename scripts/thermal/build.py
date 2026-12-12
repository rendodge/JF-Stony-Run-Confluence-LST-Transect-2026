import sys, geopandas as gpd, pandas as pd, rasterio, numpy as np
from rasterio.mask import mask
from scipy import stats
U,tif,out=sys.argv[1:4]
b=gpd.read_file(U+"/AirTemps_Boundary_JonesFalls_07012026/AirTemps_Boundary_JonesFalls_07012026.shp")
d=pd.read_csv(U+"/Temp_Location_Groups_0701.csv",encoding='utf-8-sig')
d=d[pd.to_numeric(d['Group #'],errors='coerce').notna()].copy(); d['Group #']=d['Group #'].astype(int)
lon=-d['Avg GPS Longitude (W)'].abs()
p=gpd.GeoDataFrame(d,geometry=gpd.points_from_xy(lon,d['Avg GPS Latitude (N)']),crs=4326)
r=rasterio.open(tif)
bb=b.to_crs(r.crs)
img,tr=mask(r,bb.geometry,crop=True,indexes=[1,4],filled=True,nodata=0)
gray=img[0]; alpha=img[1]
outa=np.where(alpha>0,gray,0).astype('uint8')
# store also a "valid" convention: 0 = nodata; shift real zeros to 1
outa=np.where((alpha>0)&(gray==0),1,outa)
prof=dict(driver='GTiff',dtype='uint8',count=1,width=outa.shape[1],height=outa.shape[0],crs=r.crs,transform=tr,nodata=0,compress='deflate',tiled=True)
with rasterio.open(out+"/thermal_mosaic_20260701_gray_clipped_MDstateplane_ftUS.tif","w",**prof) as o:
    o.write(outa,1)
    o.update_tags(source="Katie O'Meara DJI M3T flight 2026-07-01; Map1_Thermal_export (isCalibrated=False), clipped to AirTemps_Boundary_JonesFalls_07012026",
      units="relative 8-bit thermal brightness (higher=warmer), NOT degrees C", acquisition_EDT="12:18-12:48")
print("clipped",outa.shape, (outa>0).mean())
pp=p.to_crs(r.crs)
ft=1/0.3048006096
rows=[]
for _,s in pp.iterrows():
    rec={'stop':s['Group #']}
    for rad_m in (2,5):
        try:
            a,_=mask(r,[s.geometry.buffer(rad_m*ft)],crop=True,indexes=[1,4],filled=True,nodata=0)
            v=a[0][a[1]>0].astype(float)
            cov=(a[1]>0).sum()/max(1,(np.hypot(*np.meshgrid(np.arange(a.shape[2])-a.shape[2]/2,np.arange(a.shape[1])-a.shape[1]/2))<=rad_m*ft/0.1894).sum())
        except ValueError: v=np.array([]); cov=0
        rec[f'dn_mean_{rad_m}m']=round(v.mean(),1) if v.size else np.nan
        rec[f'dn_sd_{rad_m}m']=round(v.std(),1) if v.size else np.nan
        rec[f'coverage_{rad_m}m']=round(min(cov,1),2)
    rows.append(rec)
t=pd.DataFrame(rows)
keep=['Group #','Time First','Time Last','Avg GPS Latitude (N)','Avg GPS Longitude (W)','Avg Temperature (C)','Avg Humidity (%)','Sun or Shade (most likely)','Land Surface (most likely)']
m=d[keep].rename(columns={'Group #':'stop'}).merge(t,on='stop')
tf=pd.to_datetime(m['Time First'])
m['min_after_flight_end_1248']=((tf-pd.Timestamp('2026-07-01 12:48')).dt.total_seconds()/60).clip(lower=0).round(0)
m['in_mosaic']=m['coverage_5m']>=0.5
m.to_csv(out+"/stops_air_vs_thermal_20260701.csv",index=False)
ok=m[m.in_mosaic]
print(m[['stop','Time First','Avg Temperature (C)','dn_mean_2m','dn_mean_5m','coverage_5m','Sun or Shade (most likely)','Land Surface (most likely)']].to_string())
print("n in mosaic",len(ok))
for c in ['dn_mean_2m','dn_mean_5m']:
    print(c, stats.spearmanr(ok[c],ok['Avg Temperature (C)']), stats.pearsonr(ok[c],ok['Avg Temperature (C)']))
early=ok[ok.min_after_flight_end_1248==0]; print("within flight window n",len(early), stats.spearmanr(early['dn_mean_5m'],early['Avg Temperature (C)']) if len(early)>3 else '')
print(ok.groupby('Sun or Shade (most likely)')[['dn_mean_5m','Avg Temperature (C)']].mean())
print(ok.groupby('Land Surface (most likely)')[['dn_mean_5m','Avg Temperature (C)']].mean())
