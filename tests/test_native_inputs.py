import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mesh_search import build_guess_table,read_gradient
from xgc_io import open_bp,open_step


class MeshTests(unittest.TestCase):
    def test_triangle_candidates_include_vertices_and_centres(self):
        rz=np.array([[0,0],[1,0],[2,0],[0,1],[1,1],[2,1],[0,2],[1,2]])
        nd=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4],[3,4,7],[3,7,6]])
        bounds,inv,starts,counts,ids=build_guess_table(rz,nd)
        for t,triangle in enumerate(rz[nd]):
            for point in (*triangle,triangle.mean(axis=0)):
                i,j=np.clip(np.floor((point-bounds)*inv).astype(int),0,np.array(starts.shape)-1)
                self.assertIn(t+1,ids[starts[i,j]-1:starts[i,j]-1+counts[i,j]])

    def test_gradient_indices_and_padding(self):
        class Reader:
            data={"nelement_r":[2,1],"eindex_r":[[1,2],[2,0]],
                  "value_r":[[-2,2],[3,0]]}
            def read(self,name):
                return np.asarray(self.data[name])
        counts,indices,values=read_gradient(Reader(),"r",2)
        np.testing.assert_equal(counts,[2,1])
        np.testing.assert_equal(indices,[[1,2],[2,0]])
        np.testing.assert_equal(values,[[-2,3],[2,0]])


class StepSelectionTests(unittest.TestCase):
    def test_select_global_step_and_reshape_one_step(self):
        data=np.arange(24).reshape(2,3,4)
        class FileReader:
            def __init__(self,path):
                pass
            def available_variables(self):
                return {"gstep":{"Shape":"","AvailableStepsCount":"2"},
                        "i_f":{"Shape":"3, 4","AvailableStepsCount":"2"}}
            def read(self,name,step_selection=None,start=None,count=None):
                offset,steps=step_selection
                if name=="gstep":
                    return np.array([100,300])[offset:offset+steps]
                selection=tuple(slice(a,a+b) for a,b in zip(start,count))
                return data[(slice(offset,offset+steps),)+selection]
            def close(self):
                pass
        with TemporaryDirectory() as directory:
            (Path(directory)/"xgc.f0.bp").mkdir()
            with patch.dict(sys.modules,{"adios2":SimpleNamespace(FileReader=FileReader)}):
                with open_step(directory,"f0",300) as reader:
                    self.assertEqual(reader.scalar("gstep"),300)
                    np.testing.assert_equal(reader.read("i_f",start=[1,1],count=[2,2]),data[1,1:3,1:3])
                with self.assertRaises(ValueError):
                    with open_step(directory,"f0",200):
                        pass


@unittest.skipUnless(importlib.util.find_spec("adios2"),"ADIOS2 is not installed")
class BPTests(unittest.TestCase):
    def test_numbered_and_staged_global_steps(self):
        data=np.arange(12).reshape(3,4)
        with TemporaryDirectory() as directory:
            directory=Path(directory)
            with open_bp(directory/"xgc.f0.00010.bp","w") as writer:
                writer.write("gstep",np.array(10))
                writer.write("i_f",data,[3,4],[0,0],[3,4])
            with open_step(directory,"f0",10) as reader:
                self.assertEqual(reader.scalar("gstep"),10)
                np.testing.assert_equal(reader.read("i_f",start=[1,1],count=[2,2]),data[1:3,1:3])
            with open_bp(directory/"xgc.f0.bp","w") as writer:
                for step in (20,40):
                    writer.write("gstep",np.array(step))
                    writer.write("i_f",data+step,[3,4],[0,0],[3,4],end_step=True)
            with open_step(directory,"f0",40) as reader:
                self.assertEqual(reader.scalar("gstep"),40)
                np.testing.assert_equal(reader.read("i_f",start=[1,1],count=[2,2]),data[1:3,1:3]+40)
            with self.assertRaises(ValueError):
                with open_step(directory,"f0",30):
                    pass


if __name__=="__main__":
    unittest.main()
