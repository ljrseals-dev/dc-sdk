import hashlib, json, struct, tempfile, unittest
from pathlib import Path
from tools.mazat_export.export import accessor, triangles, build_package

def make_vrm():
    positions=struct.pack("<9f",0,0,0,1,0,0,0,1,0)
    indices=struct.pack("<3H",0,1,2)
    binary=positions+indices
    binary+=bytes((-len(binary))%4)
    doc={
      "asset":{"version":"2.0"},
      "extensions":{"VRMC_vrm":{"meta":{"name":"Fixture","authors":["Test"]}}},
      "buffers":[{"byteLength":len(positions)+len(indices)}],
      "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":len(positions)},{"buffer":0,"byteOffset":len(positions),"byteLength":len(indices)}],
      "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],
      "meshes":[{"name":"triangle","primitives":[{"attributes":{"POSITION":0},"indices":1,"mode":4}]}],
      "nodes":[],"skins":[],"materials":[],"textures":[],"images":[],"animations":[]
    }
    js=json.dumps(doc,separators=(",",":")).encode()
    js+=b" "*((-len(js))%4)
    total=12+8+len(js)+8+len(binary)
    return struct.pack("<III",0x46546c67,2,total)+struct.pack("<II",len(js),0x4e4f534a)+js+struct.pack("<II",len(binary),0x004e4942)+binary

class DreamcastExportTests(unittest.TestCase):
    def test_triangulates_triangle_strip(self):
        self.assertEqual(triangles([0,1,2,3],5),[(0,1,2),(2,1,3)])
    def test_rejects_lines(self):
        with self.assertRaises(ValueError): triangles([0,1,2],1)
    def test_accessor_cannot_escape_buffer_view(self):
        doc={"accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"VEC3"}],
             "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":12}]}
        with self.assertRaises(ValueError): accessor(doc,bytes(24),0)

    def test_exports_real_glb_mesh_to_dca1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); vrm=root/"fixture.vrm"; raw=make_vrm(); vrm.write_bytes(raw)
            cif={"format":"CIF","version":"1.0.0","coordinate_system":{"handedness":"right","up":"Y","forward":"Z"},"units":{"meters_per_unit":1.0},"provenance":{"source_sha256":hashlib.sha256(raw).hexdigest()}}
            cif_path=root/"fixture.cif.json"; cif_path.write_text(json.dumps(cif))
            output=root/"fixture.dca"
            report=build_package(vrm,cif_path,output)
            self.assertEqual(output.read_bytes()[:4],b"DCA1")
            self.assertEqual(report["meshes"][0]["triangles"],1)
    def test_rejects_invalid_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); vrm=root/"fixture.vrm"; vrm.write_bytes(make_vrm())
            cif_path=root/"fixture.cif.json"; cif_path.write_text("{}")
            with self.assertRaises(ValueError): build_package(vrm,cif_path,root/"bad.dca",max_triangles=0)

    def test_rejects_source_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); vrm=root/"fixture.vrm"; vrm.write_bytes(make_vrm())
            cif_path=root/"fixture.cif.json"; cif_path.write_text(json.dumps({"format":"CIF","version":"1.0.0","coordinate_system":{"handedness":"right","up":"Y","forward":"Z"},"units":{"meters_per_unit":1.0},"provenance":{"source_sha256":"0"*64}}))
            with self.assertRaises(ValueError): build_package(vrm,cif_path,root/"bad.dca")

if __name__=="__main__": unittest.main()
