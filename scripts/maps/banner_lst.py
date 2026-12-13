"""Page banner: calibrated drone LST in the rotated thermal frame, no markers or labels.
Usage: banner_lst.py <frame_dir> <lst_dCx10.tif> <out.jpg> [px_m=0.5]"""
import sys, json, numpy as np, rasterio, matplotlib
from rasterio.warp import reproject, Resampling
from rasterio.crs import CRS
from PIL import Image
FR,LSTF,OUT=sys.argv[1:4]; pxm=float(sys.argv[4]) if len(sys.argv)>4 else 0.5
fr=json.load(open(FR+'/frame.json')); th=fr['theta']; crs=CRS.from_wkt(fr['crs']); FT=0.3048006096
px=pxm/FT; u0,u1,v0,v1=fr['umin'],fr['umax'],fr['vmin'],fr['vmax']
W=int((u1-u0)/px); H=int((v1-v0)/px); cu,su=np.cos(th),np.sin(th)
A=rasterio.Affine(px*cu,px*su,u0*cu-v1*su,px*su,-px*cu,u0*su+v1*cu)
o=np.full((H,W),np.nan,'float32')
with rasterio.open(LSTF) as s: reproject(rasterio.band(s,1),o,src_nodata=-9999,dst_transform=A,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.bilinear)
t=o*0.1; rgba=matplotlib.colormaps['inferno']((np.clip(t,30,70)-30)/40)
rgba[np.isnan(t)]=(0.12,0.12,0.14,1)
Image.fromarray((rgba[...,:3]*255).astype('uint8')).save(OUT,quality=88)
print(W,H)
