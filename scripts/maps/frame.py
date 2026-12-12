import sys, numpy as np, rasterio, geopandas as gpd, pandas as pd, json
from rasterio.features import shapes
from rasterio.enums import Resampling
from shapely.geometry import shape
from shapely.ops import unary_union
gray,csv,out=sys.argv[1:4]
r=rasterio.open(gray); F=16
m=r.read(1,out_shape=(r.height//F,r.width//F),resampling=Resampling.nearest)>0
tr=r.transform*rasterio.Affine.scale(r.width/m.shape[1],r.height/m.shape[0])
poly=unary_union([shape(g) for g,v in shapes(m.astype('uint8'),mask=m,transform=tr) if v==1])
poly=max(poly.geoms,key=lambda p:p.area) if poly.geom_type=='MultiPolygon' else poly
rect=poly.minimum_rotated_rectangle
c=np.array(rect.exterior.coords)[:4]
edges=[(c[(i+1)%4]-c[i]) for i in range(4)]; L=[np.hypot(*e) for e in edges]
e=edges[int(np.argmax(L))]; th=np.arctan2(e[1],e[0])
if th>np.pi/2: th-=np.pi
if th<-np.pi/2: th+=np.pi
print('angle deg',np.degrees(th),'size ft',sorted(L)[-1],sorted(L)[0],'fill',poly.area/rect.area)
crs=r.crs
gpd.GeoDataFrame({'name':['thermal_mosaic_frame'],'note':["min rotated rectangle of Katie O'Meara 2026-07-01 thermal mosaic footprint"]},geometry=[rect],crs=crs).to_file(out+'/ThermalFrame_JonesFalls_20260701.shp')
t=pd.read_csv(csv)
p=gpd.GeoDataFrame(t,geometry=gpd.points_from_xy(-t['Avg GPS Longitude (W)'].abs(),t['Avg GPS Latitude (N)']),crs=4326).to_crs(crs)
ins=p[p.within(rect)]
print('stops inside',list(ins.stop))
ins.to_file(out+'/AirTempStops_InThermalFrame_20260701.shp')
# frame parameters: u along long axis
u=np.array([np.cos(th),np.sin(th)]); v=np.array([-np.sin(th),np.cos(th)])
U=c@u; V=c@v
json.dump(dict(theta=float(th),umin=float(U.min()),umax=float(U.max()),vmin=float(V.min()),vmax=float(V.max()),crs=crs.to_wkt()),open(out+'/frame.json','w'))
