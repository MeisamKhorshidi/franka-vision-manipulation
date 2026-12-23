"""Damped Jacobian pose IK and Cartesian waypoint interpolation."""
import numpy as np
import mujoco

IK_DAMPING=.05
IK_ALPHA=.5
ORIENTATION_WEIGHT=.3


def quintic(u):
    u=np.clip(u,0.,1.)
    return 10*u**3-15*u**4+6*u**5


def orientation_error(R_current,R_target):
    return .5*sum(np.cross(R_current[:,i],R_target[:,i]) for i in range(3))


def solve_ik(robot,data,target,rotation,seed):
    """Solve with a private MjData. Clip joint iterates to limits."""
    m=robot.model
    q=seed.copy()
    Jp=np.zeros((3,m.nv)); Jr=np.zeros((3,m.nv))
    for _ in range(200):
        data.qpos[robot.qids]=q
        mujoco.mj_forward(m,data)
        R=data.site_xmat[robot.tcp].reshape(3,3)
        ep=target-data.site_xpos[robot.tcp]
        er=orientation_error(R,rotation)
        angle=np.arccos(np.clip((np.trace(rotation @ R.T)-1)/2,-1,1))
        if np.linalg.norm(ep)<1e-5 and angle<1e-4:
            return q.copy()
        mujoco.mj_jacSite(m,data,Jp,Jr,robot.tcp)
        J=np.vstack((Jp[:,robot.vids],ORIENTATION_WEIGHT*Jr[:,robot.vids]))
        e=np.r_[ep,ORIENTATION_WEIGHT*er]
        dq=J.T @ np.linalg.solve(J@J.T+IK_DAMPING**2*np.eye(6),e)
        q=np.clip(q+IK_ALPHA*dq,robot.limits[:,0],robot.limits[:,1])
    raise RuntimeError(f"Pose IK failed: position residual {np.linalg.norm(ep):.6g} m")


def plan_cartesian(robot,actual,q_start,target,rotation,spacing=.002):
    """Discretize a straight Cartesian segment; warm-start successive pose IK."""
    if not np.isfinite(spacing) or spacing<=0:
        raise ValueError("Spacing must be positive")
    target=np.asarray(target,dtype=float)
    if target.shape!=(3,) or not np.all(np.isfinite(target)):
        raise ValueError("Target must be a finite XYZ coordinate")
    d=mujoco.MjData(robot.model)
    d.qpos[:]=actual.qpos; d.ctrl[:]=actual.ctrl
    d.qpos[robot.qids]=q_start
    mujoco.mj_forward(robot.model,d)
    start=d.site_xpos[robot.tcp].copy()
    progress=np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(target-start)/spacing))+1))
    q=q_start.copy(); path=[q.copy()]
    for s in progress[1:]:
        q=solve_ik(robot,d,start+s*(target-start),rotation,q)
        path.append(q.copy())
    return progress,np.stack(path)


def interpolate(route,s):
    progress,path=route
    return np.array([np.interp(s,progress,path[:,j]) for j in range(path.shape[1])])


def reverse(route):
    progress,path=route
    return 1-progress[::-1],path[::-1].copy()
