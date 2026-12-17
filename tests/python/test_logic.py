import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tools.logic.dataset import load_dataset
from tools.logic.optimizer import fit
from tools.logic.export import encode,decode
class LogicTests(unittest.TestCase):
 def test_examples(self):
  for name in ("xor","and","or","majority","parity","multiplexer"):
   ds=load_dataset(ROOT/"datasets/logic/examples"/(name+".json"));m,_=fit(ds,42)
   for x,y in ds["samples"]:self.assertEqual(m.evaluate(x),list(y),name)
   b=encode(m);self.assertEqual(encode(decode(b)),b)
 def test_checksum(self):
  ds=load_dataset(ROOT/"datasets/logic/examples/xor.json");b=bytearray(encode(fit(ds)[0]));b[-1]^=1
  with self.assertRaises(ValueError):decode(b)
 def test_seed(self):
  ds=load_dataset(ROOT/"datasets/logic/examples/parity.json");self.assertEqual(encode(fit(ds,7)[0]),encode(fit(ds,7)[0]))
if __name__=="__main__":unittest.main()
