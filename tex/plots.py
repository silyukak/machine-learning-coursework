"""Run from the repository root with the archived predictions and weights."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from silverbox.archive_checks import logged
from silverbox.arrow_review import CUT, WINDOW, rolling
from silverbox.data import load, validation_split, INIT
from silverbox.extrapolation import forces
from silverbox.final_eval import MANIFEST, OUT, SCORES

dest = Path("tex/fig")
dest.mkdir(exist_ok=True)
navy, teal, orange, blue, gold = "#122e46", "#00776f", "#c34715", "#285bb3", "#f7e4c4"
plt.rcParams.update({"font.family":"Lato", "font.size":16, "axes.labelcolor":navy,
                     "axes.linewidth":1.1, "pdf.fonttype":42, "lines.linewidth":2.3})


def export(fig, name):
    for ax in fig.axes:
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)
        ax.margins(x=0)
        ax.tick_params(length=4)
    fig.savefig(dest / (name+".pdf"), dpi=220, bbox_inches="tight", pad_inches=.04)
    plt.close(fig)


def signals(t, u, y, errors):
    for count, name in [(2, "data"), (4, "time")]:
        fig, axes = plt.subplots(count, figsize=(12, 4.7 if count==2 else 5.7),
                                 sharex=True, layout="constrained")
        for ax, v, label, c in zip(axes, [u,y], ["V1, мВ","V2, мВ"], [teal,navy]):
            ax.plot(t, v, lw=.5, color=c, rasterized=True)
            ax.set_ylabel(label)
        for ax in axes:
            ax.axvspan(t[CUT],t[-1], color=gold)
        for ax, (label, e), c in zip(axes[2:],errors.items(),[blue,orange]):
            ax.plot(t[WINDOW-1:],rolling(e[0]), color=c, lw=1.6)
            ax.set_ylim(0,100 if c==blue else 50)
            ax.set_ylabel(label,rotation=0,ha="right",va="center")
        axes[-1].set_xlabel("Время от первого прогноза, с")
        export(fig,name)


def peak(u,y,errors):
    i = np.argmax(abs(y))
    x = np.arange(-25,66)
    fig,axes = plt.subplots(3,figsize=(12,5.6),sharex=True,layout="constrained",
                            gridspec_kw={"height_ratios":[.65,1.4,1]})
    for ax in axes:
        ax.axvline(0,color="gray",lw=1,ls=":")
    axes[0].plot(x,u[i+x],color=teal,lw=1.7)
    axes[1].plot(x,y[i+x],color=navy,lw=3)
    for (name,e),col in zip(errors.items(),[blue,orange,teal]):
        if col!=teal:
            axes[1].plot(x,y[i+x]+e[0,i+x],color=col,ls="--" if col==blue else "-.")
        axes[2].plot(x,e[0,i+x],color=col)
    for ax,s in zip(axes,["V1, мВ","V2, мВ","Ошибка, мВ"]):
        ax.set_ylabel(s)
    axes[-1].set_xlabel("Отсчёты относительно максимума |V2|")
    export(fig,"peak")


def potential(fit):
    m = json.loads(MANIFEST.read_text())
    x=np.linspace(-3.1,3.1,621)
    curves,_ = forces(m,x)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for j,ax in enumerate(axes):
        ax.axvspan(x[0],(min(fit)-.0008)/.1,color=gold)
        ax.axvspan((max(fit)-.0008)/.1,x[-1],color=gold)
        for (name,(energy,f)),c in zip(curves.items(),[navy,orange,blue,teal]):
            ax.plot(x,energy if not j else f+m["duffing"]["a"]*x,color=c,
                    ls="--" if name=="Дуффинг" else "-",label=name)
        ax.set_xlabel("Координата Q")
    axes[0].set_title("Потенциал U(Q) − U(0)")
    axes[1].set_title("Нелинейная часть силы F(Q) + aQ")
    axes[0].legend(frameon=False,fontsize=13,loc="upper center",ncol=2)
    export(fig,"force")


if __name__=="__main__":
    scores=json.loads(SCORES.read_text())
    train,tests=load()
    arrow=tests["arrow_full"]
    u,y=1000*arrow.u[INIT:],1000*arrow.y[INIT:]
    with logged("defense-figures","diagnostic",scores["run_id"]) as (client,rid):
        errors={}
        for label,group in zip(["Свободная + D","pH + D","Дуффинг"],["night01_free_D","night01_ph_D","duffing_corrected"]):
            e=[]
            for row in sorted([r for r in scores["rows"] if r["group"]==group],key=lambda r:r["seed"]):
                suffix="_"+str(row["seed"]) if row["seed"] else ""
                with np.load(OUT/(group+suffix+".npz")) as f:
                    err=1000*f["arrow_full"][INIT:]-y
                np.testing.assert_allclose(np.sqrt(np.mean(err**2)),row["rmse_mv"]["arrow_full"])
                e.append(err)
            errors[label]=np.array(e)
        stats={}
        for seed,e in zip([42,43,44],errors["pH + D"]):
            windows=rolling(e[CUT:])
            stats[seed]=dict(median_mv=float(np.median(windows)),max_mv=float(max(windows)),
                             windows=len(windows),below_2mv_pct=100*float(np.mean(windows<2)))
        print(stats)
        (dest/"tail.json").write_text(json.dumps(stats,indent=2)+"\n")
        signals(np.arange(len(y))/610.35,u,y,errors)
        peak(u,y,errors)
        potential(validation_split(train)[0].y)
        for path in [Path(__file__),*dest.glob("*.pdf"),dest/"tail.json"]:
            client.log_artifact(rid,str(path))
