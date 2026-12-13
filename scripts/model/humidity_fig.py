"""Humidity at the 21 in-frame stops: RH vs air temp, RH vs elevation, and dew point vs elevation (Magnus formula).
Usage: humidity_fig.py <cross_section_stops.csv> <out.png> <out.csv>"""
import sys, numpy as np, pandas as pd, matplotlib
from scipy import stats
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
IN,OUT,CSV=sys.argv[1:4]
S=pd.read_csv(IN)[['stop','air','rh','elev']].sort_values('stop')
a,b=17.625,243.04; g=np.log(S.rh/100)+a*S.air/(b+S.air); S['dewpoint']=b*g/(a-g)
S.round(2).to_csv(CSV,index=False)
fig,ax=plt.subplots(1,3,figsize=(15,5.4))
def panel(A,x,y,c,cl,xl,yl,cm):
    r,p=stats.pearsonr(S[x],S[y]); k=np.polyfit(S[x],S[y],1)
    sc=A.scatter(S[x],S[y],c=S[c],cmap=cm,s=70,edgecolor='k',lw=.4,zorder=3)
    xx=np.linspace(S[x].min(),S[x].max(),20); A.plot(xx,np.polyval(k,xx),'k--',lw=1)
    for _,q in S.iterrows(): A.annotate(int(q.stop),(q[x],q[y]),xytext=(4,3),textcoords='offset points',fontsize=7)
    A.set_xlabel(xl); A.set_ylabel(yl); A.grid(alpha=.3); fig.colorbar(sc,ax=A,label=cl,shrink=.85)
    return r,p,k[0]
r1=panel(ax[0],'air','rh','elev','Elevation (m)','Air temperature (°C)','Relative humidity (%)','viridis')
ax[0].set_title(f'RH vs air temperature\nr = {r1[0]:.2f}; {r1[2]:+.1f} % per °C',fontsize=10)
r2=panel(ax[1],'elev','rh','air','Air temp (°C)','Elevation (m)','Relative humidity (%)','coolwarm')
ax[1].set_title(f'RH vs elevation\nr = {r2[0]:.2f}; {r2[2]*10:+.1f} % per 10 m',fontsize=10)
r3=panel(ax[2],'elev','dewpoint','air','Air temp (°C)','Elevation (m)','Dew point (°C)','coolwarm')
ax[2].set_title(f'Dew point vs elevation\nr = {r3[0]:.2f}; range {S.dewpoint.min():.1f}–{S.dewpoint.max():.1f} °C',fontsize=10)
fig.suptitle('Humidity: RH is higher on the low ground because the air is cooler; the moisture (dew point) is the same',fontsize=12,fontweight='bold')
fig.text(0.01,0,"Air temperature and RH: Protmex YT606 handheld at ~1.6 m (±0.5 °C), July 1 2026, 12:35–13:25 EDT, 21 stops inside the thermal frame. Dew point from the Magnus formula. Elevation: USGS 3DEP 1 m (stops 1–2 on a bridge deck set to 50 m).",fontsize=7.5)
fig.savefig(OUT,dpi=150)
print(r1,r2,r3, S.dewpoint.describe().round(2).to_dict())
