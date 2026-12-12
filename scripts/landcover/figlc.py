import pandas as pd, numpy as np, matplotlib, sys; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=sys.argv[2]; R=pd.read_csv(D+'/model_comparison.csv'); S=pd.read_csv(D+'/stops_with_landcover.csv'); out=sys.argv[1]
fig,ax=plt.subplots(1,3,figsize=(16,6))
rad=[10,25,50,100]
for tag,ls in (('all39','-'),('thermal21','--')):
    g=lambda nm:[R.set_index('model').loc[f'{tag}: {nm.format(r)}','LOOCV_RMSE'] for r in rad]
    ax[0].plot(rad,g('canopy{}'),'o'+ls,c='#2e7d32',label=f'canopy only ({tag})')
    ax[0].plot(rad,g('imperv{}'),'s'+ls,c='#616161',label=f'impervious only ({tag})')
    ax[0].plot(rad,g('time+canopy{}'),'^'+ls,c='#1565c0',label=f'time+canopy ({tag})')
    ax[0].axhline(R.set_index('model').loc[f'{tag}: null','LOOCV_RMSE'],c='k',ls=ls,lw=0.8)
ax[0].plot(rad,[R.set_index('model').loc[f'thermal21: time+surf+canopy{r}','LOOCV_RMSE'] for r in rad],'D--',c='#e65100',label='time+drone surface+canopy (thermal21)')
ax[0].set_xscale('log'); ax[0].set_xticks(rad); ax[0].set_xticklabels(rad); ax[0].set_xlabel('Buffer radius (m)'); ax[0].set_ylabel('Leave-one-out RMSE (°C)')
ax[0].set_title('Buffer sensitivity (black lines = no-predictor null)\nsolid: all 39 stops, dashed: 21 stops on thermal mosaic',fontsize=9); ax[0].legend(fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,-0.15),ncol=2)
sc1=ax[1].scatter(S.canopy50*100,S.air,c=S['Avg Humidity (%)'],cmap='YlGnBu',edgecolor='k',s=45); plt.colorbar(sc1,ax=ax[1],label='Relative humidity (%)')
for _,s in S.iterrows(): ax[1].annotate(int(s.stop),(s.canopy50*100,s.air),xytext=(3,3),textcoords='offset points',fontsize=6)
b,a=np.polyfit(S.canopy50*100,S.air,1); xs=np.array([0,80]); ax[1].plot(xs,a+b*xs,'k--',lw=1,label=f'fit: {b*10:.2f} °C per 10% canopy (R² 0.34, n=39)')
ax[1].set_xlabel('Tree canopy within 50 m (%), Chesapeake 1 m LULC 2021/22'); ax[1].set_ylabel('Air temperature (°C)'); ax[1].legend(fontsize=7); ax[1].set_title('Air temp vs canopy (colour = relative humidity)',fontsize=9)
sc=ax[2].scatter(S.tmin,S.dem_elev_m,c=S.air,cmap='coolwarm',edgecolor='k',s=55)
for _,s in S.iterrows(): ax[2].annotate(int(s.stop),(s.tmin,s.dem_elev_m),xytext=(3,3),textcoords='offset points',fontsize=6)
plt.colorbar(sc,ax=ax[2],label='Air temp (°C)'); ax[2].set_xlabel('Minutes since walk start (12:23)'); ax[2].set_ylabel('Ground elevation (m, USGS 3DEP 1/3")')
ax[2].set_title('Why effects are hard to separate: the route went\ndownhill and into canopy as time passed (r = −0.62)',fontsize=9)
plt.tight_layout(); plt.savefig(out,dpi=160)
