"""Controlled 2x2 approach/estimator comparison plus two shifted initial poses."""
import argparse
from pathlib import Path
import csv
import numpy as np
import mujoco

from scene import build_model,WIDTH,HEIGHT
from simulate import run,INITIAL_XY

CASES = [
    ("bbox_direct",INITIAL_XY,"bbox","direct"),
    ("top_mean_direct",INITIAL_XY,"top_mean","direct"),
    ("bbox_staged",INITIAL_XY,"bbox","staged"),
    ("top_mean_staged",INITIAL_XY,"top_mean","staged"),
    ("top_mean_staged_left",(.54,-.065),"top_mean","staged"),
    ("top_mean_staged_right",(.56,.025),"top_mean","staged"),
]


def summarize(name,xy,a):
    return dict(case=name,initial_x_m=xy[0],initial_y_m=xy[1],
        estimator=str(a["estimator"]),approach=str(a["approach"]),success=bool(a["success"]),
        placed=bool(a["placed"]),initial_error_mm=1000*float(a["initial_error"]),
        final_localization_error_mm=1000*float(a["final_localization_error"]),
        actual_placement_error_mm=1000*float(a["actual_placement_error"]),
        perceived_placement_error_mm=1000*float(a["perceived_placement_error"]),
        max_lift_mm=1000*float(a["maximum_lift"]),final_speed_m_s=float(a["final_speed"]),
        duration_s=float(a["t"][-1]),last_phase=str(a["phase"][-1]),
        final_table_force_N=float(a["table_force"][-1]),failure=str(a["failure"]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("runs/live"))
    p.add_argument("--arm-xml",type=Path);p.add_argument("--hand-xml",type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    model=build_model(args.arm_xml,args.hand_xml)
    rows=[]
    with mujoco.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        for name,xy,method,approach in CASES:
            a=run(model,renderer,xy,method,approach)
            np.savez_compressed(args.out/(name+".npz"),**a)
            row=summarize(name,xy,a);rows.append(row)
            print(f"{name:24s} success={str(row['success']):5s} "
                  f"initial={row['initial_error_mm']:.2f} mm "
                  f"final-goal={row['actual_placement_error_mm']:.2f} mm "
                  f"{row['failure'] or 'no stop'}",flush=True)
    with (args.out/"live_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    from report import plot_live
    plot_live(args.out,rows)


if __name__=="__main__":
    main()
