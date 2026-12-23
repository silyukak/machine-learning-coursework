"""Reproduce the full observation horizon for results/toda-modes.html."""
import numpy as np
from pathlib import Path
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def trajectory(seed,beta):
    rng = np.random.default_rng(seed)
    q = rng.uniform(.7,1.3,16)
    z = np.r_[q/q.mean(),rng.uniform(-.5,.5,16)]
    def rhs(t,state):
        q,p = state.reshape(2,16)
        d = np.roll(p,-1)-p
        g = -.5*np.expm1(-4*(q-1))+beta*d
        return np.concatenate([d,g-np.roll(g,1)+(.4-p*p)*p])
    sol = solve_ivp(rhs,(0,1000),z,t_eval=np.arange(20001)/20,method="DOP853",
                    rtol=1e-9,atol=1e-11,max_step=.2)
    assert sol.success and sol.y[:16].min()>0
    return sol.t,sol.y[:16]

if __name__=='__main__':
    fig,ax=plt.subplots(2,1,figsize=(10,5),height_ratios=[2,1],layout='constrained')
    for s,b,c in [(42,0,'#10776f'),(45,0,'#bd501d'),(42,.3,'#4e60b0')]:
        t,q=trajectory(s,b)
        std=q.std(0)
        print(s,b,q.min(),std[-201:].mean())
        # Envelope retains extremes even when many cycles fit into a pixel.
        a=std[:-1].reshape(-1,20)
        ax[0].fill_between(t[:-1:20],a.min(1),a.max(1),color=c,alpha=.3)
        ax[0].plot(t[:-1:20],a.mean(1),color=c,label=f'Старт {s} · β = {b}')
        ax[1].plot(t[-201:],q[0,-201:],color=c)
    for a in ax:
        a.grid(alpha=.22)
        a.set_xlabel('Модельное время')
        a.margins(x=0)
    ax[0].set_ylabel('Разброс зазоров')
    ax[0].legend(ncol=3,loc='center right')
    ax[0].set_title('Кольцо Тоды · среднее и размах σ(Q) за каждую единицу времени',loc='left')
    ax[1].set_ylabel('Зазор № 0')
    fig.savefig(Path(__file__).resolve().parents[1]/'results/toda-horizon.png',dpi=150)
