"""Execute live RGB-D pick-and-place with staged/direct approach ablations.

The controller uses a fresh image, TCP pose and simulated contact feedback.
Cube ground-truth position is logged for evaluation, not used as a target.
"""
import argparse
from pathlib import Path
import numpy as np
import mujoco

from scene import build_model, Robot, WIDTH, HEIGHT, TABLE_HEIGHT, CUBE_SIZE
from perception import observe
from planning import plan_cartesian, interpolate, quintic, reverse
from contacts import ContactMonitor, contact_guard, MIN_FINGER_FORCE

INITIAL_XY=(.540,-.035)
GOAL=np.array([.550,.120,TABLE_HEIGHT+CUBE_SIZE/2])
CLEARANCE=.080
PLACEMENT_TOLERANCE=.015


class Executor:
    def __init__(self,robot,data):
        self.robot,self.data=robot,data
        self.m=robot.model
        self.dt=self.m.opt.timestep
        self.monitor=ContactMonitor(self.m)
        self.q_command=data.qpos[robot.qids].copy()
        self.grip_command=255.
        self.rotation=data.site_xmat[robot.tcp].reshape(3,3).copy()
        self.t0=data.time
        self.log={k:[] for k in ("t","phase","states","tcp","opening","left_force",
                                "right_force","table_force","q_command","grip_command")}

    def record(self,phase):
        r,d=self.robot,self.data
        c=self.monitor.measure(d)
        fields=(d.time-self.t0,phase,d.qpos.copy(),d.site_xpos[r.tcp].copy(),
                d.qpos[r.fingers].sum(),c.left,c.right,c.table,self.q_command.copy(),self.grip_command)
        for k,v in zip(self.log,fields):
            self.log[k].append(v)
        if c.unexpected:
            raise RuntimeError(f"Unexpected contact during {phase}: {c.unexpected}")
        return c

    def plan(self,target):
        return plan_cartesian(self.robot,self.data,self.q_command,target,self.rotation)

    def phase(self,name,duration,route=None,grip=None,grasp=False,airborne=False,lower=False):
        r,d=self.robot,self.data
        q_start,g_start=self.q_command.copy(),self.grip_command
        g_end=g_start if grip is None else grip
        n=max(1,round(duration/self.dt))
        lost=0
        for k in range(n):
            s=quintic((k+1)/n)
            self.q_command=q_start.copy() if route is None else interpolate(route,s)
            self.grip_command=g_start+s*(g_end-g_start)
            d.ctrl[r.actuators]=self.q_command
            d.ctrl[r.gripper]=self.grip_command
            mujoco.mj_step(self.m,d)
            mujoco.mj_forward(self.m,d)
            if not np.all(np.isfinite(d.qpos)) or not np.all(np.isfinite(d.qvel)):
                raise RuntimeError("Invalid simulation state")
            q=d.qpos[r.qids]
            if np.any(q<r.limits[:,0]) or np.any(q>r.limits[:,1]):
                raise RuntimeError("Joint-limit violation")
            c=self.record(name)
            lost,stop=contact_guard(c,name,grasp,airborne,lower,.20*r.weight,lost,self.dt)
            if stop:
                return True
        return False


def success_checks(placed,failure,lift,actual,perceived,vertical,speed,contact,weight):
    """Criteria inherited from the original vision-guided experiment."""
    return dict(
        no_failure=not failure,
        placed=bool(placed),
        lifted=bool(lift>.10),
        actual_xy=bool(actual<PLACEMENT_TOLERANCE),
        perceived_xy=bool(perceived<PLACEMENT_TOLERANCE),
        vertical=bool(vertical<.005),
        stationary=bool(speed<.01),
        table_support=bool(abs(contact.table-weight)<.15*weight),
        released=bool(max(contact.left,contact.right)<MIN_FINGER_FORCE),
    )


def run(model,renderer,initial_xy=INITIAL_XY,method="top_mean",approach="staged",goal=GOAL):
    if approach not in ("direct","staged") or method not in ("bbox","top_mean"):
        raise ValueError("Invalid approach or estimator")
    goal=np.asarray(goal,dtype=float)
    if goal.shape!=(3,) or not np.all(np.isfinite(goal)):
        raise ValueError("Invalid goal")
    r=Robot(model)
    d=r.initialize(initial_xy)
    ex=Executor(r,d)
    options=mujoco.MjvOption()
    options.sitegroup[:]=0
    threshold=.20*r.weight
    truth_initial=d.geom_xpos[r.cube].copy()
    est_initial=np.full(3,np.nan)
    est_final=np.full(3,np.nan)
    offset=np.full(3,np.nan)
    rgb_before=np.zeros((HEIGHT,WIDTH,3),dtype=np.uint8)
    rgb_after=rgb_before.copy()
    mask_before=np.zeros((HEIGHT,WIDTH),dtype=bool)
    mask_after=mask_before.copy()
    initial_available=final_available=False
    failure=""
    placed=False
    try:
        ex.record("initial")
        est_initial,rgb_before,mask_before,_,_=observe(model,d,renderer,options,method)
        initial_available=True
        grasp_target=est_initial.copy()
        if approach=="staged":
            pre=grasp_target+[0,0,CUBE_SIZE/2+CLEARANCE]
            ex.phase("approach",3.,ex.plan(pre),grip=255.)
            descent=ex.plan(grasp_target)
            ex.phase("descent",2.,descent,grip=255.)
            lift_route=reverse(descent)
        else:
            direct=ex.plan(grasp_target)
            ex.phase("approach",3.,direct,grip=255.)
            lift_route=reverse(direct)
        ex.phase("grasp",1.5,grip=0.)
        ex.phase("stabilize",.75)
        if not ex.monitor.measure(d).bilateral():
            raise RuntimeError("Bilateral grasp not established.")
        offset=est_initial-d.site_xpos[r.tcp]
        ex.phase("lift",3.,lift_route,grasp=True)
        ex.phase("lift_hold",1.,grasp=True,airborne=True)
        transfer=goal-offset+[0,0,CLEARANCE]
        ex.phase("transport",3.,ex.plan(transfer),grasp=True,airborne=True)
        ex.phase("transport_hold",.5,grasp=True,airborne=True)
        lower=goal-offset-[0,0,.008]
        ex.phase("lower",3.,ex.plan(lower),grasp=True,lower=True)
        ex.phase("placement_hold",.3)
        if ex.monitor.measure(d).table<threshold:
            raise RuntimeError("Table support not established.")
        ex.phase("release",1.5,grip=255.)
        ex.phase("release_hold",.75)
        c=ex.monitor.measure(d)
        if c.table<.80*r.weight or max(c.left,c.right)>MIN_FINGER_FORCE:
            raise RuntimeError("Object is not independently supported by table.")
        placed=True
        retreat=d.site_xpos[r.tcp].copy()
        retreat[2]=transfer[2]
        ex.phase("retreat",3.,ex.plan(retreat),grip=255.)
        ex.phase("final_hold",1.)
    except (RuntimeError,ValueError) as err:
        failure=str(err)
    # Final observation evaluates the result; it does not command corrective motion.
    try:
        est_final,rgb_after,mask_after,_,_=observe(model,d,renderer,options,method)
        final_available=True
    except (RuntimeError,ValueError) as err:
        if not failure:
            failure=f"Final localization failed: {err}"
    truth_final=d.geom_xpos[r.cube].copy()
    out={k:np.asarray(v) for k,v in ex.log.items()}
    cube_history=out["states"][:,r.cube_qadr:r.cube_qadr+3]
    lift=float(cube_history[:,2].max()-truth_initial[2])
    actual=float(np.linalg.norm(truth_final[:2]-goal[:2]))
    perceived=float(np.linalg.norm(est_final[:2]-goal[:2]))
    vertical=float(abs(truth_final[2]-goal[2]))
    speed=float(np.linalg.norm(d.qvel[r.cube_vadr:r.cube_vadr+3]))
    checks=success_checks(placed,failure,lift,actual,perceived,vertical,speed,ex.monitor.measure(d),r.weight)
    if not all(checks.values()) and not failure:
        failure="Evaluation criteria failed: "+", ".join(k for k,v in checks.items() if not v)
    out.update(estimator=method,approach=approach,estimated_initial=est_initial,estimated_final=est_final,
        truth_initial=truth_initial,truth_final=truth_final,goal=goal,estimated_object_to_tcp_offset=offset,
        initial_error=np.linalg.norm(est_initial-truth_initial),final_localization_error=np.linalg.norm(est_final-truth_final),
        actual_placement_error=actual,perceived_placement_error=perceived,maximum_lift=lift,final_speed=speed,
        success=all(checks.values()),failure=failure,placed=placed,initial_available=initial_available,
        final_available=final_available,rgb_before=rgb_before,rgb_after=rgb_after,mask_before=mask_before,
        mask_after=mask_after,cube=cube_history,check_names=np.array(list(checks)),check_values=np.array(list(checks.values())))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--estimator",choices=("bbox","top_mean"),default="top_mean")
    p.add_argument("--approach",choices=("direct","staged"),default="staged")
    p.add_argument("--initial-xy",type=float,nargs=2,default=INITIAL_XY)
    p.add_argument("--out",type=Path,default=Path("runs/live/demo.npz"))
    p.add_argument("--arm-xml",type=Path);p.add_argument("--hand-xml",type=Path)
    args=p.parse_args()
    model=build_model(args.arm_xml,args.hand_xml)
    with mujoco.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        out=run(model,renderer,args.initial_xy,args.estimator,args.approach)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out,**out)
    print(f"Success: {out['success']} | initial error: {1000*out['initial_error']:.2f} mm | "
          f"placement error: {1000*out['actual_placement_error']:.2f} mm | {out['failure'] or 'no stop'}")
    print("Saved:",args.out)


if __name__=="__main__":
    main()
