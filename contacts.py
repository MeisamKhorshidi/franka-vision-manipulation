"""Contact measurements and simulation-only grasp guards."""
from dataclasses import dataclass
import numpy as np
import mujoco

MIN_FINGER_FORCE=.05

@dataclass(frozen=True)
class Contact:
    left: float
    right: float
    table: float
    unexpected: tuple = ()

    def bilateral(self):
        return min(self.left,self.right)>MIN_FINGER_FORCE


class ContactMonitor:
    def __init__(self, model):
        self.model=model
        self.cube=model.geom("cube_geom").id
        self.table=model.geom("tabletop").id
        self.left=model.body("grip_left_finger").id
        self.right=model.body("grip_right_finger").id

    def measure(self,data):
        m=self.model
        totals=np.zeros(3)
        unexpected=set()
        for i in range(data.ncon):
            c=data.contact[i]
            g1,g2=int(c.geom1),int(c.geom2)
            allowed=False
            if self.cube in (g1,g2):
                other=g2 if g1==self.cube else g1
                body=m.geom_bodyid[other]
                idx=2 if other==self.table else 0 if body==self.left else 1 if body==self.right else None
                if idx is not None:
                    allowed=True
                    if c.efc_address>=0:
                        wrench=np.zeros(6)
                        mujoco.mj_contactForce(m,data,i,wrench)
                        totals[idx]+=max(0.,wrench[0])
            if not allowed and c.dist<=0:
                names=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,g) or str(g) for g in (g1,g2)]
                unexpected.add(tuple(sorted(names)))
        return Contact(*map(float,totals),tuple(sorted(unexpected)))


def contact_guard(contact,phase,require_grasp,require_airborne,stop_on_table,threshold,lost,dt):
    """Return (consecutive grasp-loss steps, stop lowering)."""
    if contact.unexpected:
        raise RuntimeError(f"Unexpected contact during {phase}: {contact.unexpected}")
    if phase in ("approach","retreat") and max(contact.left,contact.right)>MIN_FINGER_FORCE:
        raise RuntimeError(f"Unexpected finger contact during {phase}.")
    if stop_on_table and contact.table>=threshold:
        return lost,True
    if require_grasp:
        lost=0 if contact.bilateral() else lost+1
        if lost*dt>.10:
            raise RuntimeError(f"Grasp lost during {phase}.")
    if require_airborne and contact.table>threshold:
        raise RuntimeError(f"Unexpected table support during {phase}.")
    return lost,False
