import json,sys,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
c=json.load(open('/tmp/work/cal.json')); P=np.vstack([np.load(f'/tmp/work/{k}_pairs.npy') for k in c['images']])
fig,ax=plt.subplots(figsize=(8,7)); ax.hexbin(P[:,0],P[:,1],gridsize=60,bins='log',cmap='Greys')
x=np.arange(0,256); ax.plot(x,c['a']+c['b']*x,'r',label=f"T = {c['a']:.1f} + {c['b']:.3f}·gray\nR² {c['r2']:.2f}, RMSE {c['rmse']:.1f} °C")
ax.set_xlabel('Mosaic gray value'); ax.set_ylabel('R-JPEG surface temperature (°C)'); ax.legend(fontsize=8)
ax.set_title(f"Calibration: {len(c['images'])} registered images,\n{c['n']:,} 0.5 m pixel pairs",fontsize=10)
plt.tight_layout(); plt.savefig(sys.argv[1]+'/calibration_gray_to_C.png',dpi=150)
