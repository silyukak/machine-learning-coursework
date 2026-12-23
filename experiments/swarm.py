"""Run from repository root with .venv/bin/python experiments/swarm.py."""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp

T = 300
# Carrillo, D'Orsogna & Panferov, Fig 2.1, unnormalised forces.
CA, CR, LA, ALPHA, BETA = .5, 1., 3., 1.6, .5

def initial(mode,seed,alpha,N):
    rng = np.random.default_rng(seed)
    phi = np.arange(N)*2*np.pi/N + rng.normal(0,.035,N)
    x = rng.uniform(1.5,3.5,(N,1))*np.stack([np.cos(phi),np.sin(phi)],1)
    if mode=='parallel':
        theta = rng.normal(0,.18,N)
    else:
        sign = np.ones(N)
        if mode=='counter':
            sign[::2] = -1
        theta = phi + sign*np.pi/2 + rng.normal(0,.18,N)
    v = np.sqrt(alpha/BETA)*np.stack([np.cos(theta),np.sin(theta)],1)
    return np.stack([x,v]).ravel()

def metrics(y):
    x,v=y
    r=x-x.mean(1,keepdims=True)
    radius=np.linalg.norm(r,axis=2)
    u=v/np.linalg.norm(v,axis=2,keepdims=True)
    a=(r[:,:,0]*u[:,:,1]-r[:,:,1]*u[:,:,0])/radius
    return np.stack([np.linalg.norm(u.mean(1),axis=1), a.mean(1),abs(a).mean(1),
                     np.sqrt((radius**2).mean(1))],axis=1)

def simulate(N,mode,lr=.5,scale=1,alpha=ALPHA,seed=42,rtol=1e-8):
    I,J = np.triu_indices(N,1)
    def rhs(t,z):
        x,v=z.reshape(2,N,2)
        d=x[I]-x[J]
        r=np.sqrt((d*d).sum(1))
        f=scale*(CR/lr*np.exp(-r/lr)-CA/LA*np.exp(-r/LA))/r
        pair=d*f[:,None]
        acc=(alpha-BETA*(v*v).sum(1,keepdims=True))*v
        for k in range(2):
            acc[:,k]+=np.bincount(I,pair[:,k],N)-np.bincount(J,pair[:,k],N)
        return np.stack([v,acc]).ravel()
    sol=solve_ivp(rhs,(0,T),initial(mode,seed,alpha,N),t_eval=np.linspace(0,T,T*10+1),
                  method='DOP853',rtol=rtol,atol=rtol*1e-2,max_step=.2)
    assert sol.success
    y=sol.y.T.reshape(-1,2,N,2).transpose(1,0,2,3)
    return y,metrics(y)

# Keep exploratory controls as well as the published interaction parameters.
cases = [(96,'single'),(96,'counter'),(96,'parallel'),
         (32,'single'),(32,'counter'),(32,'parallel'),
         (32,'parallel',2.4),
         (32,'single',.5,4),(32,'counter',.5,4),(32,'parallel',.5,4),
         (32,'single',.5,1,1.),(32,'counter',.5,1,1.),(32,'parallel',.5,1,1.)]
labels = {'single':'По касательной','counter':'Встречный старт','parallel':'В одну сторону'}
out = Path(__file__).resolve().parents[1]/'results'

def export(runs):
    from regime_check import compare
    import base64, json, csv
    payload=[]
    out.mkdir(exist_ok=True)
    with (out/'swarm.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['N','start','lr','strength_multiplier','alpha','seed','t','polarization','signed_rotation','absolute_rotation','rms_radius'])
        for case,(y,m) in zip(cases,runs,strict=True):
            n,mode,lr,scale,alpha=(*case,*(.5,1,ALPHA)[len(case)-2:])
            if case == (96,"single"): mill=y
            if case == (96,"parallel"): compare(mill,y)
            for k,row in enumerate(m):
                writer.writerow([n,mode,lr,scale,alpha,42,k/10,*row.round(8)])
            x,v=y
            r=x-x.mean(1,keepdims=True)
            extent=np.maximum(3.8,1.08*np.abs(r).max(axis=(1,2)))
            angle=np.arctan2(v[:,:,1],v[:,:,0])
            enc=np.stack([r[:,:,0]/extent[:,None],r[:,:,1]/extent[:,None],angle/np.pi],axis=2)
            # Fixed 0.1 display cadence. Compression affects graphics only.
            raw=base64.b64encode(np.rint(enc*32767).astype('<i2').tobytes()).decode()
            label=f'{n} · {labels[mode]}'
            if lr!=.5: label+=' · ℓᵣ = 2,4'
            if scale!=1: label+=' · 4× сила'
            if alpha!=ALPHA: label+=' · α = 1'
            payload.append(dict(name=label,n=n,frames=raw,m=np.column_stack([m,extent]).round(5).tolist()))
            print(label,m[-501:].mean(0).round(4),flush=True)
    template=Path(__file__).with_name('swarm.html').read_text()
    (out/'swarm.html').write_text(template.replace('DATA_HERE',json.dumps(payload,ensure_ascii=False,separators=(',',':'))))

if __name__=='__main__':
    export(simulate(*case) for case in cases)
