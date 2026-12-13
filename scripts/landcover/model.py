import pandas as pd, numpy as np, statsmodels.formula.api as smf, itertools, sys
S=pd.read_csv(sys.argv[1]); L=pd.read_csv(sys.argv[2]); D=pd.read_csv(sys.argv[3])
S=S.rename(columns={'Avg Temperature (C)':'air'}).drop(columns=['Sun or Shade (most likely)'],errors='ignore')  # sun/shade judged unreliable by R. Dodge; not used
S['tmin']=(pd.to_datetime(S['Time First'])-pd.Timestamp('2026-07-01 12:23')).dt.total_seconds()/60
S=S.merge(D,on='stop'); S['surf']=S['surface_C_5m']
W=L.pivot(index='stop',columns='radius_m',values=['canopy','imperv','water'])
W.columns=[f'{a}{b}' for a,b in W.columns]; S=S.merge(W.reset_index(),on='stop')
import os as _o
_OVF=_o.path.join(_o.path.dirname(_o.path.abspath(__file__)),'..','..','data','derived','stop_overrides.csv')
if _o.path.exists(_OVF):   # bridge-deck stops (original IDs): DEM/land cover replaced, see file
    for _,o in pd.read_csv(_OVF).iterrows():
        m=S.stop==o.stop_orig; S.loc[m,'dem_elev_m']=o.elev_m
        for r in (10,25,50,100): S.loc[m,[f'canopy{r}',f'imperv{r}',f'water{r}']]=[o.canopy_frac,o.imperv_frac,o.water_frac]
def loocv(f,d):
    e=[]
    for i in d.index:
        m=smf.ols(f,d.drop(i)).fit(); e.append(d.air[i]-m.predict(d.loc[[i]]).iloc[0])
    return np.sqrt(np.mean(np.square(e)))
rows=[]
def run(name,f,d):
    m=smf.ols(f,d).fit(); rows.append(dict(model=name,n=len(d),k=len(m.params)-1,R2=round(m.rsquared,2),adjR2=round(m.rsquared_adj,2),AICc=round(m.aic+2*(len(m.params))*(len(m.params)+1)/(len(d)-len(m.params)-1),1),LOOCV_RMSE=round(loocv(f,d),2),
        coefs='; '.join(f'{k}={v:.2f} (p={m.pvalues[k]:.2f})' for k,v in m.params.items() if k!='Intercept')))
A=S.copy(); T=S[S.in_mosaic].copy()
for d,tag in ((A,'all39'),(T,'thermal21')):
    run(f'{tag}: null','air~1',d)
    run(f'{tag}: time','air~tmin',d)
    run(f'{tag}: elev','air~dem_elev_m',d)
    for r in (10,25,50,100):
        run(f'{tag}: canopy{r}','air~canopy%d'%r,d)
        run(f'{tag}: imperv{r}','air~imperv%d'%r,d)
        run(f'{tag}: time+canopy{r}','air~tmin+canopy%d'%r,d)
    run(f'{tag}: time+elev','air~tmin+dem_elev_m',d)
for r in (10,25,50,100):
    run(f'thermal21: surf','air~surf',T) if r==10 else None
    run(f'thermal21: surf+canopy{r}','air~surf+canopy%d'%r,T)
    run(f'thermal21: time+surf+canopy{r}','air~tmin+surf+canopy%d'%r,T)
run('thermal21: time+surf','air~tmin+surf',T)
R=pd.DataFrame(rows); pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
print(R.to_string()); R.to_csv(sys.argv[4]+'/model_comparison.csv',index=False); S.to_csv(sys.argv[4]+'/stops_with_landcover.csv',index=False)
print(S[['tmin','dem_elev_m','canopy25','canopy50','imperv25']].corr().round(2))
