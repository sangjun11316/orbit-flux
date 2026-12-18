from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np

import grid
from field_following import projection_arrays
from potential import perturbing_potential


class DistributionTests(unittest.TestCase):
    def test_average_and_periodic_plane_windows(self):
        native=np.arange(4*3*6*5,dtype=float).reshape(4,3,6,5)
        class Reader:
            path="synthetic"
            variables={"i_f":{}, "e_f":{}}
            def shape(self,name):
                return native.shape
            def read(self,name,start=None,count=None):
                return native[tuple(slice(a,a+b) for a,b in zip(start,count))]
        @contextmanager
        def fake_step(*args):
            yield Reader()
        grid.f0_nmu=2
        grid.f0_nvp=2
        grid.nnode=6
        grid.min_node=2
        grid.max_node=4
        grid.min_node_ff=1
        grid.max_node_ff=6
        grid.tempi_rows=np.array([[10]*6,[100]*6])
        with patch("grid.open_step",fake_step):
            grid.readf0("xgc1","unused",6,100,1,100)
            np.testing.assert_allclose(grid.df0g[...,0],native[:,:,1:4,:].mean(0,keepdims=True).transpose(3,2,1,0))
            self.assertEqual(grid.tempi[0],100)
            grid.readf0("xgc1","unused",1,100,1,100)
            grid.readf0_xgc1_turb(0,0,"unused",100,1,100,True)
            np.testing.assert_equal(grid.df0g[...,0],native[[3,0,1],:,1:4,:].transpose(3,2,1,0))
            grid.readf0_xgc1_turb(1,0,"unused",100,1,100,True)
            np.testing.assert_equal(grid.df0g[...,0],native[[0,1,2],:,1:4,:].transpose(3,2,1,0))
            np.testing.assert_equal(grid.df0g_low[...,0],native[[0,1,2],:,:1,:].transpose(3,2,1,0))
            grid.readf0_xgc1_turb2(1,2,"unused",100,1,100,True)
            np.testing.assert_equal(grid.df0g[...,0],native[[1,2,3,0],:,1:4,:].transpose(3,2,1,0))

    def test_axisymmetric_distribution_without_plane_axis(self):
        native=np.arange(3*6*5,dtype=float).reshape(3,6,5)
        class Reader:
            path="synthetic XGCa"
            variables={"i_f":{}}
            def shape(self,name):
                return native.shape
            def read(self,name,start=None,count=None):
                return native[tuple(slice(a,a+b) for a,b in zip(start,count))]
        @contextmanager
        def fake_step(*args):
            yield Reader()
        grid.f0_nmu=2
        grid.f0_nvp=2
        grid.nnode=6
        grid.min_node=2
        grid.max_node=4
        grid.tempi_rows=np.array([[100]*6])
        with patch("grid.open_step",fake_step):
            grid.readf0("xgca","unused",6,100,1,100)
            self.assertEqual(grid.nphi,1)
            np.testing.assert_equal(grid.df0g[:,:,:,0,0],native[:,1:4,:].transpose(2,1,0))


class ProjectionTests(unittest.TestCase):
    def test_projected_values_and_padded_slots(self):
        count=np.array([3,1,2,0])
        index=np.array([[1,2,3],[4,0,0],[2,4,0],[0,0,0]])
        weights=np.array([[.2,.3,.5],[1,0,0],[.4,.6,0],[0,0,0]])
        nodes,p,distance=projection_arrays(count,index,weights,[1,1,2,0],4)
        field=np.array([10,20,30,40])
        self.assertEqual(nodes[0,3],0)
        np.testing.assert_allclose((p[:,:3]*field[nodes[:,:3]-1]).sum(axis=0),[23,40,32])
        np.testing.assert_equal(distance,[1,1,2,0])
        self.assertTrue(np.all(nodes[:,1]>0))

    def test_field_following_electric_field_cpu(self):
        grid.nnode=3
        grid.nphi=4
        grid.min_node=1
        grid.max_node=3
        grid.B=np.array([[0]*3,[0]*3,[2.0]*3])
        grid.basis=np.ones(3,dtype=int)
        grid.nelement_r=grid.nelement_z=np.zeros(3,dtype=int)
        grid.dpot_turb=np.tile(np.array([0.,1.,0.,-1.])[:,None,None],(1,3,1))
        idx=np.arange(1,4)[:,None]
        nodes,p,dx=projection_arrays([1]*3,idx,np.ones((3,1)),np.ones(3),3)
        for stem in ("1dp","hdp"):
            setattr(grid,"ff_"+stem+"_nd",np.stack([nodes,nodes],axis=-1))
            setattr(grid,"ff_"+stem+"_p",np.stack([p,p],axis=-1))
            setattr(grid,"ff_"+stem+"_dx",np.stack([dx,dx],axis=-1))
        grid.Eturb("xgc1",True,False,1,True,False)
        np.testing.assert_allclose(grid.Ephi[:,0,0,0],[-.5,-.5,.5,.5])


class PotentialTests(unittest.TestCase):
    def test_reference_is_not_subtracted_from_nonaxisymmetric_field(self):
        pot0=np.array([5.,6.])
        dpot=np.array([[3.,5.],[7.,9.]])
        reference=dpot.mean(axis=0)
        pure=perturbing_potential("xgc1",pot0,dpot,pot0,reference,False,True)
        np.testing.assert_equal(pure,dpot-reference)
        np.testing.assert_equal(perturbing_potential("xgc1",pot0,dpot,pot0,reference,True,True),pure)
        np.testing.assert_equal(perturbing_potential("xgca",pot0,dpot[:1],pot0,dpot[0],True,True),[[0,0]])


if __name__=="__main__":
    unittest.main()
