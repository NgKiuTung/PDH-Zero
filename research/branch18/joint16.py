import numpy as np,json,csv
from pathlib import Path
D=Path(__file__).resolve().parent/'branch16'
z=np.load(D/'results.npz')
y=np.concatenate([z['y'],np.load(D/'extra.npy')],axis=1)
d=y[:,:,1]-y[:,:,0]
u=d[:,:,20]-d[:,:,3]+6*d[:,:,22]+2*d[:,:,7]-d[:,:,8]-6*d[:,:,9]
rng=np.random.default_rng(16061)
idx=rng.integers(256,size=(10000,256))
out={}
for k,x in [('utility',u),('earned',d[:,:,20]),('high',d[:,:,22]),('principal',d[:,:,3]),('feed',d[:,:,8]),('winner',d[:,:,9])]:
    a=x[:,:12].sum(1);b=x[:,12:].sum(1)
    out[k]=dict(agree=int((a*b>0).sum()),reverse=int((a*b<0).sum()),ties=int((a*b==0).sum()),counts=int((x!=0).sum()))
for name in ['pc_cal','pc_cal_positive']:
    g=d*z[name+'_mask'][:,None,None]
    out[name]={j:np.quantile(g[:,:,j].mean(1)[idx].mean(1)*100,[.025,.975]).tolist() for j in [20,3,22,8,9,6]}
v=d[:,16:,8];counts=(v!=0).sum(1)
out['third_feed']=dict(obs=int((v.sum(1)**2).sum()),expected=int(counts.sum()))
with (D/'all24.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['root','world','positive','rank','base0','base1','principal0','principal1','horse0','horse1','share0','share1','feed0','feed1','fed_winner0','fed_winner1','net0','net1'])
    for i in range(256):
        for j in range(24):w.writerow([i,j,int(z['pc_cal_positive_mask'][i]),int(z['pc_cal_mask'][i]),*y[i,j].T[[20,3,4,2,8,9,6]].flatten()])
(D/'joint.json').write_text(json.dumps(out,indent=2));print(out)
