"""Produce publication-friendly plots from the recorded and live experiments."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE="#416c9f";TEAL="#07877c";ORANGE="#bd842f";GRAY="#718096";RED="#b94e45"


def save(fig,p):
    fig.savefig(p,dpi=150,facecolor="white",bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def plot_recorded(out,rows,trials):
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
    names=["Known position\nscripted","Box + direct\nvision","Top mean + staged\nvision"]
    colors=[BLUE,ORANGE,TEAL]
    for i,r in enumerate(rows):
        if np.isfinite(r["initial_localization_error_mm"]):
            b=axes[0].bar(i,r["initial_localization_error_mm"],color=colors[i],width=.65)
            axes[0].bar_label(b,fmt="%.2f",padding=3,fontsize=10)
        else:
            axes[0].text(i,.5,"N/A",ha="center",color=GRAY,fontsize=10)
        b=axes[1].bar(i,r["max_lift_mm"],color=colors[i],width=.65)
        axes[1].bar_label(b,fmt="%.1f",padding=3,fontsize=10)
        b=axes[2].bar(i,r["final_goal_distance_mm"],color=colors[i],width=.65)
        axes[2].bar_label(b,fmt="%.2f",padding=3,fontsize=10)
    axes[2].axhline(15,color=GRAY,ls="--",label="15 mm vision criterion")
    axes[2].legend(fontsize=8,frameon=False)
    for ax,title in zip(axes,["Initial localization error (mm)","Maximum cube lift (mm)","Final XY distance to goal (mm)"]):
        ax.set_title(title,fontsize=11,weight="bold")
        ax.set_xticks(range(3),names,fontsize=9)
        ax.set_ylim(0,ax.get_ylim()[1]*1.22)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("Baseline simulation experiments | Scripted reference, stopped attempt, successful revision",fontsize=14,weight="bold")
    fig.supxlabel("The failed attempt stopped before grasping; its final-goal distance is not a successful placement measurement.",fontsize=9)
    save(fig,out/"recorded_comparison.png")

    a=trials[-1]
    t=a["t"]
    c=a["cube"]
    fig,axes=plt.subplots(3,1,figsize=(11,7.3),sharex=True,layout="constrained")
    axes[0].plot(t,1000*(c[:,2]-a["truth_initial"][2]),label="Cube lift",color=TEAL,lw=2)
    axes[0].plot(t,1000*(a["tcp"][:,2]-a["truth_initial"][2]),label="TCP relative to initial cube center",color=BLUE,lw=1.5)
    axes[0].set_ylabel("Height (mm)");axes[0].legend(frameon=False,ncol=2)
    axes[1].plot(t,a["left_force"],color=BLUE,label="Left finger")
    axes[1].plot(t,a["right_force"],color=TEAL,ls="--",label="Right finger")
    axes[1].plot(t,a["table_force"],color=ORANGE,label="Table")
    axes[1].set_ylabel("Normal force (N)");axes[1].legend(frameon=False,ncol=3)
    axes[2].plot(t,1000*a["opening"],color=GRAY,lw=2)
    axes[2].set_ylabel("Gripper opening (mm)");axes[2].set_xlabel("Simulation time (s)")
    phase_groups=[("Approach",["approach"],"#dae8f6"),("Descend",["descent"],"#e6eef8"),
                  ("Grasp",["grasp","stabilize"],"#f7e5c6"),("Lift",["lift","lift_hold"],"#d9f1e7"),
                  ("Transport",["transport","transport_hold"],"#d4ebe9"),
                  ("Place",["lower","placement_hold"],"#f7e5c6"),("Release",["release","release_hold"],"#ece7f5"),
                  ("Retreat",["retreat","final_hold"],"#e5e7eb")]
    for label,phases,color in phase_groups:
        m=np.isin(a["phase"],phases)
        if m.any():
            start,end=t[m][[0,-1]]
            for ax in axes:
                ax.axvspan(start,end,color=color,alpha=.65,zorder=-3)
            axes[0].text((start+end)/2,1.02,label,transform=axes[0].get_xaxis_transform(),ha="center",fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2);ax.set_xlim(0,t[-1])
    fig.suptitle("Recorded top-mean + staged task | Contact, lift and gripper timeline",fontsize=14,weight="bold")
    save(fig,out/"execution_timeline.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for i,a in enumerate(trials[1:]):
        label=("Box + direct (stopped)","Top mean + staged (success)")[i]
        color=(ORANGE,TEAL)[i]
        for ax,horiz in zip(axes,(0,1)):
            ax.plot(1000*a["tcp"][:,horiz],1000*a["tcp"][:,2],label=label,color=color,lw=2)
            ax.plot(1000*a["cube"][:,horiz],1000*a["cube"][:,2],color=color,ls="--",lw=1.5)
            ax.scatter(1000*a["tcp"][-1,horiz],1000*a["tcp"][-1,2],marker="o",color=color,s=35)
            ax.scatter(1000*a["goal"][horiz],1000*a["goal"][2],marker="*",color=BLUE,s=90,zorder=5)
            ax.set(xlabel=f"World {'XY'[horiz]} (mm)",ylabel="World Z (mm)")
            ax.axhline(350,color=GRAY,ls=":",lw=1)
            ax.grid(alpha=.2)
    axes[0].legend(frameon=False,fontsize=9)
    fig.suptitle("Original approach comparison | TCP (solid), cube (dashed), goal (star)",fontsize=14,weight="bold")
    save(fig,out/"approach_paths.png")


def plot_live(out,rows):
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
    fixed=rows[:4]
    labels=["Box\nDirect","Top mean\nDirect","Box\nStaged","Top mean\nStaged"]
    for i,r in enumerate(fixed):
        color=TEAL if r["success"] else ORANGE
        for ax,key in zip(axes,("initial_error_mm","max_lift_mm","actual_placement_error_mm")):
            b=ax.bar(i,r[key],width=.65,color=color)
            ax.bar_label(b,fmt="%.2f",padding=3,fontsize=9)
    for ax,y in zip(axes,("Initial localization error (mm)","Maximum cube lift (mm)","Final XY distance to goal (mm)")):
        ax.set_xticks(range(4),labels);ax.set_ylabel(y);ax.set_ylim(0,ax.get_ylim()[1]*1.2);ax.grid(axis="y",alpha=.2)
    axes[1].axhline(100,color=GRAY,ls="--",label="100 mm criterion")
    axes[2].axhline(15,color=GRAY,ls="--",label="15 mm criterion")
    for ax in axes[1:]: ax.legend(frameon=False,fontsize=9,loc="upper right")
    fig.suptitle("Live 2 × 2 comparison | Same initial cube, independently varied factors",weight="bold")
    fig.supxlabel("Teal = all criteria passed; orange = stopped or criteria missed. Box + staged placed the cube but missed the lift criterion.",fontsize=9)
    save(fig,out/"live_comparison.png")

    # Visualize exactly the live staged top-mean run, including its final observation.
    with np.load(out/"top_mean_staged.npz",allow_pickle=False) as a:
        fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
        for ax,suffix,err_key in zip(axes,("before","after"),("initial_error","final_localization_error")):
            rgb=a["rgb_"+suffix].copy()
            mask=a["mask_"+suffix]
            if mask.any():
                image=(rgb.astype(float)*.43).astype(np.uint8)
                image[mask]=rgb[mask]
                ax.imshow(image)
                ax.set_title(f"{suffix.capitalize()} | 3D localization error {1000*float(a[err_key]):.2f} mm")
            else:
                ax.imshow(rgb)
                ax.set_title(f"{suffix.capitalize()} | Segmentation unavailable")
            ax.axis("off")
        status="criteria passed" if bool(a["success"]) else "criteria not met"
        fig.suptitle(f"Fresh RGB-D localization | Staged top mean ({status})",weight="bold",fontsize=14)
        save(fig,out/"live_perception.png")
