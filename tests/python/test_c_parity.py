import ctypes,subprocess,tempfile,unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.logic.dataset import load_dataset
from tools.logic.optimizer import fit
from tools.logic.export import encode
class Gate(ctypes.Structure):
 _fields_=[("truth_table",ctypes.c_uint8),("input_a",ctypes.c_uint32),("input_b",ctypes.c_uint32),("input_c",ctypes.c_uint32)]
class Model(ctypes.Structure):
 _fields_=[("input_count",ctypes.c_uint32),("gate_count",ctypes.c_uint32),("output_count",ctypes.c_uint32),("gates",ctypes.POINTER(Gate)),("outputs",ctypes.POINTER(ctypes.c_uint32))]
class CParity(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.tmp=tempfile.TemporaryDirectory();so=Path(cls.tmp.name)/"liblogic.so"
  subprocess.run(["cc","-shared","-fPIC","-std=c11","-I",str(ROOT/"include"),str(ROOT/"src/ml/logic.c"),str(ROOT/"src/ml/logic_model.c"),str(ROOT/"src/ml/logic_dcm1.c"),"-o",str(so)],check=True)
  cls.lib=ctypes.CDLL(str(so));cls.lib.dc_logic_dcm1_read.argtypes=[ctypes.POINTER(ctypes.c_uint8),ctypes.c_size_t,ctypes.POINTER(Gate),ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint32),ctypes.c_size_t,ctypes.POINTER(Model)];cls.lib.dc_logic_dcm1_read.restype=ctypes.c_int
  cls.lib.dc_logic_model_eval.argtypes=[ctypes.POINTER(Model),ctypes.POINTER(ctypes.c_uint8),ctypes.c_size_t,ctypes.POINTER(ctypes.c_uint8),ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t];cls.lib.dc_logic_model_eval.restype=ctypes.c_int
 @classmethod
 def tearDownClass(cls):cls.tmp.cleanup()
 def test_python_c_parity(self):
  for name in ("xor","and","or","majority","parity","multiplexer"):
   ds=load_dataset(ROOT/"datasets/logic/examples"/(name+".json"));pm,_=fit(ds,42);blob=encode(pm);buf=(ctypes.c_uint8*len(blob)).from_buffer_copy(blob);g=(Gate*len(pm.gates))();o=(ctypes.c_uint32*len(pm.outputs))();cm=Model()
   self.assertEqual(self.lib.dc_logic_dcm1_read(buf,len(blob),g,len(g),o,len(o),ctypes.byref(cm)),0,name)
   work=(ctypes.c_uint8*len(g))()
   for x,y in ds["samples"]:
    ci=(ctypes.c_uint8*len(x))(*x);co=(ctypes.c_uint8*len(o))()
    self.assertEqual(self.lib.dc_logic_model_eval(ctypes.byref(cm),ci,len(x),co,len(o),work,len(work)),0)
    self.assertEqual(list(co),pm.evaluate(x),name)
 def test_bad_checksum_rejected(self):
  ds=load_dataset(ROOT/"datasets/logic/examples/xor.json");b=bytearray(encode(fit(ds)[0]));b[-1]^=1;buf=(ctypes.c_uint8*len(b)).from_buffer_copy(b);g=(Gate*1)();o=(ctypes.c_uint32*1)();m=Model()
  self.assertNotEqual(self.lib.dc_logic_dcm1_read(buf,len(b),g,1,o,1,ctypes.byref(m)),0)
if __name__=="__main__":unittest.main()
