"""Build and render the FR3, Panda hand, table and fixed RGB-D camera."""
import mujoco
import numpy as np


WIDTH, HEIGHT, FOVY = 640, 480, 50.
CAMERA="agentview"
CAMERA_POS=np.array([1.12,-.65,.85])
LOOK_AT=np.array([.48,.05,.40])
TABLE_HEIGHT, TABLE_THICKNESS, CUBE_SIZE = .35,.05,.05
CUBE_X,CUBE_Y=.5545,0.


def camera_axes(position,target):
    forward=target-position
    forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.])
    if np.linalg.norm(right)<1e-8:
        raise ValueError("Viewing direction parallel to vertical up")
    right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    return right,up


def build_model(arm_xml=None, hand_xml=None):
    if arm_xml is None or hand_xml is None:
        import mujoco_menagerie as mm
        arm_xml=arm_xml or mm.get("franka_fr3").path()/"scene.xml"
        hand_xml=hand_xml or mm.get("franka_emika_panda").path()/"hand.xml"
    spec=mujoco.MjSpec.from_file(str(arm_xml))
    hand=mujoco.MjSpec.from_file(str(hand_xml))
    spec.attach(hand,site=spec.site("attachment_site"),prefix="grip_")
    spec.body("grip_hand").add_site(name="grasp_tcp",pos=[0,0,.103],
                                    size=[.008]*3,rgba=[.1,1,.1,1])
    box=mujoco.mjtGeom.mjGEOM_BOX
    spec.worldbody.add_geom(name="tabletop",type=box,
        pos=[CUBE_X,CUBE_Y,TABLE_HEIGHT-TABLE_THICKNESS/2],
        size=[.22,.22,TABLE_THICKNESS/2],rgba=[.55,.55,.55,1],
        friction=[.8,.005,.0001],condim=3,contype=1,conaffinity=1)
    leg_height=TABLE_HEIGHT-TABLE_THICKNESS
    for i,dx in enumerate([-.18,.18]):
        for j,dy in enumerate([-.18,.18]):
            spec.worldbody.add_geom(name=f"table_leg_{i}_{j}",type=box,
                pos=[CUBE_X+dx,CUBE_Y+dy,leg_height/2],
                size=[.025,.025,leg_height/2],rgba=[.35,.35,.35,1],contype=1,conaffinity=1)
    cube=spec.worldbody.add_body(name="cube",
        pos=[CUBE_X,CUBE_Y,TABLE_HEIGHT+CUBE_SIZE/2+.08])
    cube.add_joint(name="cube_free",type=mujoco.mjtJoint.mjJNT_FREE)
    cube.add_geom(name="cube_geom",type=box,size=[CUBE_SIZE/2]*3,mass=.1,
                  rgba=[.9,.35,.1,1],friction=[.8,.005,.0001],condim=3,contype=1,conaffinity=1)
    right,up=camera_axes(CAMERA_POS,LOOK_AT)
    spec.worldbody.add_camera(name=CAMERA,pos=CAMERA_POS.tolist(),
                             xyaxes=np.r_[right,up].tolist(),fovy=FOVY)
    model=spec.compile()
    if model.nq!=16 or model.cam_bodyid[model.camera(CAMERA).id]!=0:
        raise RuntimeError("Expected original 16-coordinate scene and fixed world camera")
    model.vis.global_.offwidth=max(WIDTH,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(HEIGHT,model.vis.global_.offheight)
    return model


def restore_state(model,data,qpos):
    if qpos.shape!=(model.nq,) or not np.all(np.isfinite(qpos)):
        raise ValueError("Invalid saved scene state")
    data.qpos[:]=qpos
    data.qvel[:]=0
    mujoco.mj_forward(model,data)


def capture_rgbd(renderer,data,options):
    renderer.disable_depth_rendering()
    renderer.update_scene(data,camera=CAMERA,scene_option=options)
    rgb=renderer.render().copy()
    renderer.enable_depth_rendering()
    try:
        renderer.update_scene(data,camera=CAMERA,scene_option=options)
        depth=renderer.render().copy()
    finally:
        renderer.disable_depth_rendering()
    return rgb,depth


class Robot:
    """Resolve named indices once and initialize the simulation at the home pose."""
    def __init__(self, model):
        self.model = model
        names = [f"fr3_joint{i}" for i in range(1, 8)]
        joints = np.array([model.joint(n).id for n in names])
        self.qids = model.jnt_qposadr[joints]
        self.vids = model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.fingers = np.array([model.jnt_qposadr[model.joint(f"grip_finger_joint{i}").id] for i in (1,2)])
        self.actuators = np.array([model.actuator(n).id for n in names])
        self.gripper = model.actuator("grip_actuator8").id
        self.tcp = model.site("grasp_tcp").id
        self.cube = model.geom("cube_geom").id
        joint = model.joint("cube_free").id
        self.cube_qadr = int(model.jnt_qposadr[joint])
        self.cube_vadr = int(model.jnt_dofadr[joint])
        self.weight = model.body_mass[model.body("cube").id]*abs(model.opt.gravity[2])
        self.home = model.key("home").qpos[self.qids].copy()

    def initialize(self, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)) or np.any(np.abs(xy-[CUBE_X,CUBE_Y])>.15):
            raise ValueError("Initial cube must be inside the tabletop workspace")
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[self.qids] = self.home
        d.qpos[self.fingers] = .04
        d.ctrl[self.actuators] = self.home
        d.ctrl[self.gripper] = 255.
        mujoco.mj_forward(m,d)
        R = d.site_xmat[self.tcp].reshape(3,3)
        yaw = np.arctan2(R[1,0],R[0,0])
        a = self.cube_qadr
        d.qpos[a:a+7] = [*xy,TABLE_HEIGHT+CUBE_SIZE/2+.001,np.cos(yaw/2),0,0,np.sin(yaw/2)]
        d.qvel[:] = 0
        mujoco.mj_forward(m,d)
        for _ in range(round(1/m.opt.timestep)):
            mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        return d
