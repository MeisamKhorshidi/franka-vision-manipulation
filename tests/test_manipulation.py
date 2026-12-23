"""Algorithm, guards, and recorded-data regression tests (no renderer required)."""
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
from geometry import intrinsics, camera_to_world, depth_to_cloud
from localization import segment_cube, estimate_centers
from planning import quintic, reverse, interpolate, orientation_error, plan_cartesian
from contacts import Contact, contact_guard
from simulate import success_checks
from benchmark import load_recording, summarize, phase_metrics, CASES

DATA=Path(__file__).resolve().parents[1]/"data"


class PlanningTests(unittest.TestCase):
    def test_quintic_endpoints(self):
        np.testing.assert_allclose(quintic(np.array([0,.5,1])),[0,.5,1])
        self.assertTrue(np.all(np.diff(quintic(np.linspace(0,1,100)))>=0))

    def test_reversal(self):
        p=np.array([0,.25,1.]);q=np.array([[0.,2],[1,3],[2,4]])
        a,b=reverse((p,q))
        np.testing.assert_allclose(a,[0,.75,1.])
        np.testing.assert_array_equal(b,q[::-1])
        np.testing.assert_allclose(interpolate((a,b),1),q[0])

    def test_interpolation(self):
        route=(np.array([0.,1.]),np.array([[0.,1.],[2.,3.]]))
        np.testing.assert_allclose(interpolate(route,.25),[.5,1.5])

    def test_orientation_error(self):
        R=np.eye(3)
        np.testing.assert_allclose(orientation_error(R,R),0)
        a=.2;T=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1.]])
        np.testing.assert_allclose(orientation_error(R,T),[0,0,np.sin(a)])

    def test_cartesian_ik_private_state(self):
        # Three-axis prismatic test rig: evaluates the same Jacobian solver.
        m=mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body><joint type="slide" axis="1 0 0" range="-.1 .1"/>
        <joint type="slide" axis="0 1 0" range="-.1 .1"/>
        <joint type="slide" axis="0 0 1" range="-.1 .1"/>
        <geom type="sphere" size=".01" mass="1"/><site name="tcp"/></body></worldbody></mujoco>""")
        d=mujoco.MjData(m);mujoco.mj_forward(m,d)
        r=SimpleNamespace(model=m,qids=np.arange(3),vids=np.arange(3),limits=m.jnt_range.copy(),tcp=0)
        target=np.array([.035,.02,.01])
        p,q=plan_cartesian(r,d,d.qpos.copy(),target,np.eye(3))
        np.testing.assert_allclose(q[-1],target,atol=1e-5)
        np.testing.assert_allclose(d.qpos,0)
        self.assertTrue(np.all(np.diff(p)>0))
        self.assertTrue(np.all(q>=r.limits[:,0]) and np.all(q<=r.limits[:,1]))
        with self.assertRaises(RuntimeError):
            plan_cartesian(r,d,d.qpos.copy(),np.array([.2,0,0]),np.eye(3),spacing=.2)


class ContactTests(unittest.TestCase):
    def test_bilateral(self):
        self.assertTrue(Contact(.10,.11,0).bilateral())
        self.assertFalse(Contact(.10,.01,0).bilateral())

    def test_unexpected_contact(self):
        with self.assertRaisesRegex(RuntimeError,"Unexpected contact"):
            contact_guard(Contact(0,0,0,(("arm","table"),)),"lift",True,False,False,.2,0,.002)

    def test_approach_stop(self):
        with self.assertRaisesRegex(RuntimeError,"Unexpected finger"):
            contact_guard(Contact(.1,0,.98),"approach",False,False,False,.2,0,.002)

    def test_lost_grasp(self):
        lost,stop=contact_guard(Contact(.2,0,0),"lift",True,False,False,.2,49,.002)
        self.assertEqual(lost,50);self.assertFalse(stop)
        with self.assertRaisesRegex(RuntimeError,"Grasp lost"):
            contact_guard(Contact(.2,0,0),"lift",True,False,False,.2,lost,.002)
        self.assertEqual(contact_guard(Contact(.2,.2,0),"lift",True,False,False,.2,49,.002)[0],0)

    def test_airborne(self):
        with self.assertRaisesRegex(RuntimeError,"Unexpected table support"):
            contact_guard(Contact(.1,.1,.5),"transport",True,True,False,.2,0,.002)

    def test_lowering_stop(self):
        self.assertTrue(contact_guard(Contact(.1,.1,.25),"lower",True,False,True,.2,0,.002)[1])
        self.assertFalse(contact_guard(Contact(.1,.1,.1),"lower",True,False,True,.2,0,.002)[1])

    def test_success_criteria(self):
        def check(lift=.102,actual=.003,placed=True):
            return success_checks(placed,"",lift,actual,.004,.0001,.00001,Contact(0,0,.981),.981)
        self.assertTrue(all(check().values()))
        self.assertFalse(check(lift=.093)["lifted"])
        self.assertFalse(check(actual=.016)["actual_xy"])
        self.assertFalse(check(placed=False)["placed"])


class PerceptionTests(unittest.TestCase):
    def test_intrinsics_and_axes(self):
        K=intrinsics(640,480,50)
        np.testing.assert_allclose(K[0,0],514.68166092)
        np.testing.assert_allclose(camera_to_world([[1,2,3]],np.zeros(3),np.eye(3)),[[1,-2,-3]])

    def test_invalid_depth(self):
        rgb=np.ones((1,2,3),dtype=np.uint8)*255
        c,p=depth_to_cloud(rgb,np.array([[1.,np.nan]]),np.ones((1,2),bool),np.eye(3),
                           np.zeros(3),np.eye(3),crop=False)
        np.testing.assert_allclose(c,[[0,0,-1,1,1,1]])
        np.testing.assert_array_equal(p,[[0,0]])

    def test_known_cube(self):
        x,y=np.meshgrid(np.linspace(.50,.55,10),np.linspace(-.025,.025,10))
        p=np.c_[x.ravel(),y.ravel(),np.full(x.size,.4)]
        c=np.c_[p,np.tile([.8,.3,.1],(len(p),1))]
        c=np.vstack((c,[.48,0,.38,.1,.1,.1]))
        cube,_=segment_cube(c)
        self.assertEqual(len(cube),100)
        centers,top=estimate_centers(cube)
        np.testing.assert_allclose(centers["top_mean"],[.525,0,.375],atol=1e-12)
        self.assertEqual(len(top),100)

    def test_insufficient_segmentation(self):
        with self.assertRaises(ValueError):
            segment_cube(np.zeros((10,6)))


class RecordingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trials=[load_recording(DATA/(name+".npz")) for name,_,_,_ in CASES]
        cls.rows=[summarize(*case,a) for case,a in zip(CASES,cls.trials)]

    def test_original_success_and_failure(self):
        self.assertEqual([r["recorded_success"] for r in self.rows],[True,False,True])
        self.assertEqual(self.rows[1]["last_phase"],"approach")
        self.assertIn("Unexpected finger contact",self.rows[1]["failure"])

    def test_same_shifted_initial_state(self):
        np.testing.assert_allclose(self.trials[1]["truth_initial"],self.trials[2]["truth_initial"],atol=1e-12)
        np.testing.assert_allclose(self.trials[1]["goal"],self.trials[2]["goal"])

    def test_localization_regression(self):
        self.assertAlmostEqual(self.rows[1]["initial_localization_error_mm"],17.952,places=2)
        self.assertAlmostEqual(self.rows[2]["initial_localization_error_mm"],3.152,places=2)

    def test_actual_placement_regression(self):
        for row,error in zip(self.rows,[2.323,155.322,2.823]):
            self.assertAlmostEqual(row["final_goal_distance_mm"],error,places=2)

    def test_lift_and_support(self):
        row=self.rows[2]
        self.assertAlmostEqual(row["max_lift_mm"],102.081,places=2)
        self.assertAlmostEqual(row["final_table_force_N"],.981,places=5)
        self.assertEqual(row["final_left_force_N"],0)
        self.assertEqual(row["final_right_force_N"],0)

    def test_phases_and_duration(self):
        a=self.trials[2];rows=phase_metrics("top_mean_staged",a)
        self.assertEqual(sum(x["sample_count"] for x in rows),len(a["t"]))
        self.assertAlmostEqual(sum(x["duration_s"] for x in rows),float(a["t"][-1]),places=7)
        self.assertEqual(rows[0]["phase"],"initial")
        self.assertEqual(rows[-1]["phase"],"final_hold")


if __name__=="__main__":
    unittest.main()
