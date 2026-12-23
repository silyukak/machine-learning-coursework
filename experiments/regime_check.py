"""Negative control for the D'Orsogna experiment. Run in experiments/swarm.py."""
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
ALPHA, BETA=1.6,.5
def free_error(y,start,h=5,alpha=ALPHA):
    """Position RMSE per particle with Rayleigh propulsion alone, exact initial state."""
    x,v=y[:,start*10]
    speed=np.linalg.norm(v,axis=1,keepdims=True)
    target=np.sqrt(alpha/BETA)
    # Exact distance travelled, integrating the scalar Rayleigh speed.
    ratio=target/speed
    dist=target/alpha*(np.log(np.exp(alpha*h)+np.sqrt(np.exp(2*alpha*h)+ratio**2-1))-np.log1p(ratio))
    dx=x+dist*v/speed-y[0,(start+h)*10]
    return np.sqrt(np.mean((dx*dx).sum(axis=1)))

def compare(mill, flock):
    fig,axes=plt.subplots(2,4,figsize=(12,6),layout='constrained')
    for row,(y,label) in enumerate([(mill,'Вращение'),(flock,'Общий курс')]):
        for a,t in zip(axes[row,:3],[0,10,295]):
            x,v=y[:,10*t]
            r=x-x.mean(0)
            a.set(xlim=(-4,4),ylim=(-4,4),aspect='equal',xticks=[],yticks=[])
            a.quiver(*r.T,*v.T,angles='xy',scale_units='xy',scale=3.1,
                     color=['#147769','#bb531e'][row],width=.009)
            if row==0: a.set_title(f't = {t}')
        axes[row,0].set_ylabel(label,fontsize=13)
        a=axes[row,-1]
        times=np.arange(296)
        errors=[free_error(y,t) for t in times]
        print(label, errors[0],errors[-1])
        a.semilogy(times,errors,color=['#147769','#bb531e'][row])
        a.set_ylim(1e-5,20)
        a.grid(alpha=.22)
        if row==0: a.set_title('Ошибка при U = 0')
        else: a.set_xlabel('Начало прогноза')
    fig.suptitle("Один потенциал · 96 частиц · прогноз на 5 единиц времени",fontsize=16)
    fig.savefig(Path(__file__).resolve().parents[1]/'results/regime-check.png',dpi=150)
    plt.close(fig)
