"""Why drone LST adds no skill for air temp: (a) air vs LST at the 21 stops, coloured by elevation; (b) held-out error with/without LST.
Usage: lst_no_gain_fig.py <model_split_stop_predictors.csv> <model_split_results.csv> <out.png>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
D=pd.read_csv(sys.argv[1]); R=pd.read_csv(sys.argv[2]).set_index('model')
fig,(a,b)=plt.subplots(1,2,figsize=(13,4.6),gridspec_kw=dict(width_ratios=[1.1,1],wspace=0.62))
sc=a.scatter(D.lst5,D.air,c=D.elev,cmap='terrain',vmin=15,vmax=70,s=70,edgecolor='k',zorder=3)
for x,y,s in zip(D.lst5,D.air,D.stop): a.annotate(str(s),(x,y),xytext=(4,4),textcoords='offset points',fontsize=7,path_effects=[pe.withStroke(linewidth=2,foreground='w')])
k=np.polyfit(D.lst5,D.air,1); xx=np.linspace(D.lst5.min(),D.lst5.max(),2); a.plot(xx,np.polyval(k,xx),c='#d95f02',lw=1.5,ls='--')
r=D.lst5.corr(D.air); a.set_xlabel('Drone land surface temperature at stop (°C, 5 m mean)'); a.set_ylabel('Measured air temperature (°C)')
a.set_title(f'(a) Air vs surface temperature, 21 stops\nr = {r:.2f}, slope {k[0]:.2f} °C per °C (least-squares, dashed)',loc='left',fontsize=10)
plt.colorbar(sc,ax=a,label='Ground elevation (m)')
M=[('null (train mean)','Mean only'),('LST','LST only'),('elev+canopy50','Elevation + canopy'),('LST+elev+canopy50','Elevation + canopy + LST')]
cols=['#bdbdbd','#d95f02','#1b7837','#7570b3']
for i,((m,l),c) in enumerate(zip(M,cols)):
    lo,hi=map(float,R.loc[m,'repeated_IQR'].split('–')); md=R.loc[m,'repeated_median_RMSE']
    b.barh(i,md,color=c,edgecolor='k'); b.errorbar(md,i,xerr=[[md-lo],[hi-md]],fmt='none',ecolor='k',capsize=4)
    b.text(hi+0.04,i,f'{md:.2f} °C',va='center',fontsize=9)
b.set_yticks(range(len(M))); b.set_yticklabels([l for _,l in M]); b.invert_yaxis(); b.set_xlim(0,2.1)
b.set_xlabel('Held-out error, RMSE (°C): median and IQR of 2000 random 14/7 splits')
b.set_title('(b) Adding LST does not improve predictions',loc='left',fontsize=10)
fig.text(0.01,-0.04,"LST: thermal imaging Katie O'Meara (calibrated ±~4 °C). Air temp: R. Dodge. Surface temperature explains little of air temperature here (r = 0.30), and nothing once elevation is in the model.",fontsize=7.5)
fig.savefig(sys.argv[3],dpi=170,bbox_inches='tight')
print(round(r,2),k, D[['lst5','elev']].corr().iloc[0,1])
