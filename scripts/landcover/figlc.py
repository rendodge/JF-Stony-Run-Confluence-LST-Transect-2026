import pandas as pd, numpy as np, matplotlib, sys; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os as _os, sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..')); import figstyle
D=sys.argv[2]; R=pd.read_csv(D+'/model_comparison.csv'); S=pd.read_csv(D+'/stops_with_landcover.csv'); out=sys.argv[1]
CW=pd.read_csv(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..','..','data','frame','stop_renumber_crosswalk.csv')).set_index('stop_orig').stop_new  # label in-frame stops with their new 1-21 IDs
LB=lambda so: str(CW[int(so)]) if int(so) in CW.index else ''
fig,ax=plt.subplots(1,3,figsize=(22,8.5),layout='constrained')
rad=[10,25,50,100]
for tag,ls in (('all39','-'),('thermal21','--')):
    g=lambda nm:[R.set_index('model').loc[f'{tag}: {nm.format(r)}','LOOCV_RMSE'] for r in rad]
    ax[0].plot(rad,g('canopy{}'),'o'+ls,c='#2e7d32',label=f'canopy only ({tag})')
    ax[0].plot(rad,g('imperv{}'),'s'+ls,c='#616161',label=f'impervious only ({tag})')
    ax[0].plot(rad,g('time+canopy{}'),'^'+ls,c='#1565c0',label=f'time+canopy ({tag})')
    ax[0].axhline(R.set_index('model').loc[f'{tag}: null','LOOCV_RMSE'],c='k',ls=ls,lw=0.8)
ax[0].plot(rad,[R.set_index('model').loc[f'thermal21: time+surf+canopy{r}','LOOCV_RMSE'] for r in rad],'D--',c='#e65100',label='time+drone surface+canopy (thermal21)')
ax[0].set_xscale('log'); ax[0].set_xticks(rad); ax[0].set_xticklabels(rad); ax[0].set_xlabel('Buffer radius (m)'); ax[0].set_ylabel('Leave-one-out RMSE (°C)')
ax[0].set_title('Buffer sensitivity\nblack = null; solid = 39 stops,\ndashed = 21 stops on the mosaic',fontsize=9); ax[0].legend(fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,-0.18),ncol=1)
sc1=ax[1].scatter(S.canopy50*100,S.air,c=S['Avg Humidity (%)'],cmap='YlGnBu',edgecolor='k',s=45); plt.colorbar(sc1,ax=ax[1],label='Relative humidity (%)')
for _,s in S.iterrows(): ax[1].annotate(LB(s.stop),(s.canopy50*100,s.air),xytext=(3,3),textcoords='offset points',fontsize=6)
b,a=np.polyfit(S.canopy50*100,S.air,1); xs=np.array([0,80]); ax[1].plot(xs,a+b*xs,'k--',lw=1,label=f'fit: {b*10:.2f} °C per\n10% canopy (R² {np.corrcoef(S.canopy50,S.air)[0,1]**2:.2f})')
ax[1].set_xlabel('Tree canopy within 50 m (%)'); ax[1].set_ylabel('Air temperature (°C)'); ax[1].legend(fontsize=7); ax[1].set_title('Air temp vs canopy\n(colour = humidity)',fontsize=9)
sc=ax[2].scatter(S.dem_elev_m,S.air,c=S.canopy50*100,cmap='Greens',edgecolor='k',s=55)
for _,s_ in S.iterrows(): ax[2].annotate(LB(s_.stop),(s_.dem_elev_m,s_.air),xytext=(3,3),textcoords='offset points',fontsize=6)
b2,a2=np.polyfit(S.dem_elev_m,S.air,1); xs=np.array([S.dem_elev_m.min(),S.dem_elev_m.max()]); ax[2].plot(xs,a2+b2*xs,'k--',lw=1,label=f'fit: {b2*10:.2f} °C per 10 m')
plt.colorbar(sc,ax=ax[2],label='Canopy within 50 m (%)'); ax[2].legend(fontsize=7,loc='lower right')
ax[2].set_xlabel('Ground elevation (m)'); ax[2].set_ylabel('Air temperature (°C)')
ax[2].set_title('Air temp vs elevation\n(colour = canopy)',fontsize=9)
plt.savefig(out,dpi=160)
