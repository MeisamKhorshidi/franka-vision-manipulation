"""Render the recorded successful episode; replay is not live control."""
import argparse
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scene import build_model,restore_state,CAMERA

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=HERE/"data/top_mean_staged.npz")
    p.add_argument("--out",type=Path,default=Path("runs/replay"))
    p.add_argument("--fps",type=int,default=10)
    p.add_argument("--speed",type=float,default=2.)
    p.add_argument("--arm-xml",type=Path);p.add_argument("--hand-xml",type=Path)
    a=p.parse_args()
    if not 1<=a.fps<=30 or not np.isfinite(a.speed) or a.speed<=0:
        p.error("Choose positive playback speed and 1–30 fps")
    a.out.mkdir(parents=True,exist_ok=True)
    with np.load(a.input,allow_pickle=False) as f:
        t,states,phases=f["t"],f["states"],f["phase"]
    model=build_model(a.arm_xml,a.hand_xml);d=mujoco.MjData(model)
    options=mujoco.MjvOption();options.sitegroup[:]=0

    def render(renderer,i):
        restore_state(model,d,states[i])
        renderer.update_scene(d,camera=CAMERA,scene_option=options)
        return renderer.render().copy()

    selected=("initial","approach","stabilize","lift_hold","transport_hold","final_hold")
    snapshots=[]
    with mujoco.Renderer(model,height=300,width=400) as renderer:
        for name in selected:
            inds=np.flatnonzero(phases==name)
            if len(inds):
                i=int(inds[-1]);snapshots.append((name,t[i],render(renderer,i)))
        frames=[]
        for ts in np.r_[np.arange(t[0],t[-1],a.speed/a.fps),t[-1]]:
            i=min(len(t)-1,int(np.searchsorted(t,ts)))
            frames.append(Image.fromarray(render(renderer,i)))
        frames[0].save(a.out/"replay.gif",save_all=True,append_images=frames[1:],
                       duration=round(1000/a.fps),loop=0,optimize=True)
    if snapshots:
        fig,axes=plt.subplots(2,3,figsize=(11,6),layout="constrained")
        for ax in axes.flat: ax.axis("off")
        for ax,(name,ts,rgb) in zip(axes.flat,snapshots):
            ax.imshow(rgb);ax.set_title(f"{name.replace('_',' ').title()} | {ts:.2f} s",fontsize=11)
        fig.suptitle("Pick-and-place | Re-rendered recorded configurations",weight="bold",fontsize=15)
        fig.savefig(a.out/"stages.png",dpi=150,facecolor="white")
        plt.close(fig)
    print("Saved playback and snapshots:",a.out)


if __name__=="__main__":
    main()
