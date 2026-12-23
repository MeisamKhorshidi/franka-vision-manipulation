"""Recompute results from the three unmodified recorded simulation experiments.

No renderer, model download, or physics replay is required for this benchmark.
"""
from pathlib import Path
import argparse
import csv
import numpy as np

HERE=Path(__file__).resolve().parent
CASES=[
    ("known_position","known position","scripted direct",False),
    ("bbox_direct","bbox","direct",True),
    ("top_mean_staged","top_mean","staged",True),
]


def load_recording(path):
    with np.load(path,allow_pickle=False) as f:
        a={k:f[k] for k in f.files}
    n=len(a["t"])
    if n<2 or a["states"].shape!=(n,16) or a["tcp"].shape!=(n,3):
        raise ValueError("Unexpected recorded state layout")
    if np.any(np.diff(a["t"])<=0) or not np.all(np.isfinite(a["states"])):
        raise ValueError("Invalid recorded sequence")
    # For the original model: 7 arm + 2 finger coordinates; cube free joint starts at 9.
    a["cube"]=a["states"][:,9:12]
    for k in ("phase","opening","left_force","right_force","table_force"):
        if a[k].shape!=(n,):
            raise ValueError(f"Unexpected {k} layout")
    if "truth_initial" not in a:
        a["truth_initial"]=a["cube_initial"]
        a["truth_final"]=a["cube"][-1]
        a["goal"]=a["cube_goal"]
    return a


def summarize(name,method,approach,vision,a):
    actual=1000*np.linalg.norm(a["truth_final"][:2]-a["goal"][:2])
    initial=1000*np.linalg.norm(a["estimated_initial"]-a["truth_initial"]) if vision else float("nan")
    final=1000*np.linalg.norm(a["estimated_final"]-a["truth_final"]) if vision else float("nan")
    perceived=1000*np.linalg.norm(a["estimated_final"][:2]-a["goal"][:2]) if vision else float("nan")
    lift=1000*(a["cube"][:,2].max()-a["truth_initial"][2])
    return dict(case=name,estimator=method,approach=approach,recorded_success=bool(a["success"]),
        initial_localization_error_mm=float(initial),final_localization_error_mm=float(final),
        final_goal_distance_mm=float(actual),perceived_final_goal_distance_mm=float(perceived),
        max_lift_mm=float(lift),duration_s=float(a["t"][-1]),
        last_phase=str(a["phase"][-1]),final_left_force_N=float(a["left_force"][-1]),
        final_right_force_N=float(a["right_force"][-1]),final_table_force_N=float(a["table_force"][-1]),
        failure=str(a["failure"]))


def phase_metrics(name,a):
    rows=[]
    phases=a["phase"];dt=float(np.median(np.diff(a["t"])))
    ordered=list(dict.fromkeys(phases.tolist()))
    for phase in ordered:
        m=phases==phase
        rows.append(dict(case=name,phase=phase,start_s=float(a["t"][m][0]),end_s=float(a["t"][m][-1]),
                         sample_count=int(m.sum()),duration_s=0. if phase=="initial" else float(dt*m.sum()),
                         max_left_force_N=float(a["left_force"][m].max()),max_right_force_N=float(a["right_force"][m].max()),
                         max_table_force_N=float(a["table_force"][m].max()),max_cube_z_m=float(a["cube"][m,2].max())))
    return rows


def write_rows(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader();w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--out",type=Path,default=Path("runs/recorded"))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[];phases=[];trials=[]
    for name,method,app,vision in CASES:
        a=load_recording(args.data/(name+".npz"));trials.append(a)
        row=summarize(name,method,app,vision,a);rows.append(row);phases.extend(phase_metrics(name,a))
        print(f"{name:20s} success={str(row['recorded_success']):5s} "
              f"lift={row['max_lift_mm']:.2f} mm | final-goal={row['final_goal_distance_mm']:.2f} mm | "
              f"{row['failure'] or 'no stop'}")
    write_rows(args.out/"recorded_summary.csv",rows);write_rows(args.out/"phase_metrics.csv",phases)
    from report import plot_recorded
    plot_recorded(args.out,rows,trials)


if __name__=="__main__":
    main()
