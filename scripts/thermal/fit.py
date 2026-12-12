import json, numpy as np
reg=json.load(open('reg.json'))
P=[];per=[]
for k,v in reg.items():
    p=np.load(f'{k}_pairs.npy'); g,t=p[:,0],p[:,1]
    b,a=np.polyfit(g,t,1); per.append((k[13:19],v['r'],round(a,1),round(b,3),len(g)))
    if v['r']>=0.7: P.append(p)
for x in per: print(x)
P=np.vstack(P); g,t=P[:,0],P[:,1]
b,a=np.polyfit(g,t,1); pred=a+b*g; res=t-pred
print('pooled n',len(g),'T = %.2f + %.4f*gray'%(a,b),'R2',round(1-res.var()/t.var(),3),'RMSE',round(res.std(),2),'MAE',round(np.abs(res).mean(),2))
c2=np.polyfit(g,t,2); r2=t-np.polyval(c2,g); print('quad',c2,'RMSE',round(r2.std(),2))
# binned
bins=np.arange(0,256,16)
for lo in bins:
    m=(g>=lo)&(g<lo+16)
    if m.sum()>50: print(lo, m.sum(), round(np.median(t[m]),1), round(a+b*(lo+8),1))
# leave-one-image-out
errs=[]
ks=[k for k,v in reg.items() if v['r']>=0.7]
for k in ks:
    tr=np.vstack([np.load(f'{j}_pairs.npy') for j in ks if j!=k]); te=np.load(f'{k}_pairs.npy')
    bb,aa=np.polyfit(tr[:,0],tr[:,1],1); e=te[:,1]-(aa+bb*te[:,0]); errs.append((k[13:19],round(e.mean(),2),round(e.std(),2)))
print('LOIO bias/sd',errs)
json.dump(dict(a=a,b=b,quad=list(c2),n=int(len(g)),rmse=float(res.std()),r2=float(1-res.var()/t.var()),images=ks),open('cal.json','w'))
