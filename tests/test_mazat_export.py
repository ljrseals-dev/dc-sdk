import json, struct, tempfile, hashlib, unittest
from pathlib import Path
from tools.mazat_export.export import triangles, build_package

class DreamcastExportTests(unittest.TestCase):
 def test_triangulates_triangle_strip(self):
  self.assertEqual(triangles([0,1,2,3],5),[(0,1,2),(2,1,3)])
 def test_rejects_lines(self):
  with self.assertRaises(ValueError): triangles([0,1,2],1)

if __name__=="__main__": unittest.main()
