from model13 import *
import model12
@torch.inference_mode()
def main():
    setup8()
    nodes,y=model12.data('test')
    _,_,ctx=inputs(None,device)
    x=features12(nodes,ctx)
    lock=read_json(D/'lock.json')
    scores={}
    for name in ['uniform','adaptive']:
        estimates=[]
        for seed in seeds:
            f=D/f'{name}{seed}.pt'
            assert digest(f)==lock['weights'][f.name]['sha']
            ck=torch.load(f,map_location=device,weights_only=True)
            net=network().eval();net.load_state_dict(ck['state'])
            a=net(((x-ck['mu'])/ck['sd']).clamp(-4,4))
            estimates.append((a[:,1]-a[:,0]).cpu().numpy())
        scores[name]=np.mean(estimates,0)@lock['utility']
    z=np.load(D/'paired.npz')
    out={}
    for key,Y,M in [('prior',y,{k:s>0 for k,s in scores.items()}),('current',z['y'],{k:z[k+'_positive'] for k in scores})]:
        r={};values=[]
        for k,m in M.items():
            a=Y[:,:,0];v=a.copy();v[m]=Y[m,:,1];values.append(v)
            r[k]=dict(roots=int(m.sum()),delta=(v-a).sum((0,1)).tolist(),lost=int((v[:,:,22]<a[:,:,22]).sum()),added=int((v[:,:,22]>a[:,:,22]).sum()))
        diff=values[1]-values[0]
        rng=np.random.default_rng(13090)
        idx=rng.integers(len(Y),size=(10000,len(Y)))
        r['contrast']=diff.sum((0,1)).tolist()
        r['ci100']={j:np.quantile(diff[:,:,j].mean(1)[idx].mean(1)*100,[.025,.975]).tolist() for j in [3,20,22,6,9]}
        out[key]=r
    atomic_json(D/'positive.json',out)
    print(out)
if __name__=='__main__':main()
