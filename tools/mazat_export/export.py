"""Bounded VRM-to-DCA1 mesh exporter for Dreamcast asset packages.

Exports static/skinned mesh streams from GLB accessors. Materials and textures are
reported as unsupported in this first increment; they are never silently claimed
as converted. No runtime code or Zero subsystem is modified.
"""
from __future__ import annotations
import argparse, hashlib, json, math, struct
from pathlib import Path

MAX_INPUT = 256 * 1024 * 1024
MAX_VERTICES = 65535
MAX_TRIANGLES = 100000
COMPONENT = {5120:("b",1),5121:("B",1),5122:("h",2),5123:("H",2),5125:("I",4),5126:("f",4)}
WIDTH = {"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}

def read_glb(path: Path):
    raw=path.read_bytes()
    if len(raw)<28 or len(raw)>MAX_INPUT: raise ValueError("GLB size outside configured bounds")
    magic,version,total=struct.unpack_from("<III",raw)
    if magic!=0x46546c67 or version!=2 or total!=len(raw): raise ValueError("invalid GLB header")
    pos=12; doc=None; binary=None
    while pos<len(raw):
        if pos+8>len(raw): raise ValueError("truncated GLB chunk")
        size,kind=struct.unpack_from("<II",raw,pos);pos+=8;end=pos+size
        if size%4 or end>len(raw): raise ValueError("invalid GLB chunk bounds")
        if kind==0x4e4f534a:
            if doc is not None or size>16*1024*1024: raise ValueError("duplicate/oversized JSON chunk")
            doc=json.loads(raw[pos:end].decode("utf-8").rstrip(" \x00"))
        elif kind==0x004e4942:
            if binary is not None: raise ValueError("duplicate BIN chunk")
            binary=raw[pos:end]
        else: raise ValueError("unsupported GLB chunk")
        pos=end
    if not isinstance(doc,dict) or binary is None: raise ValueError("missing GLB JSON/BIN")
    if "VRMC_vrm" not in doc.get("extensions",{}): raise ValueError("input is not VRM 1.0")
    return raw,doc,binary

def accessor(doc,binary,index):
    if not isinstance(index,int) or not 0 <= index < len(doc.get("accessors",[])):
        raise ValueError("accessor index is invalid")
    acc=doc["accessors"][index]
    if "sparse" in acc or "bufferView" not in acc:
        raise ValueError("sparse or bufferView-less accessors are unsupported")
    view_index=acc["bufferView"]
    if not isinstance(view_index,int) or not 0 <= view_index < len(doc.get("bufferViews",[])):
        raise ValueError("accessor bufferView reference is invalid")
    view=doc["bufferViews"][view_index]
    if view.get("buffer",0)!=0:
        raise ValueError("external buffer reference is unsupported")
    try:
        fmt,size=COMPONENT[acc["componentType"]]
        width=WIDTH[acc["type"]]
    except (KeyError,TypeError):
        raise ValueError("unsupported accessor component or shape")
    stride=view.get("byteStride",size*width)
    view_start=view.get("byteOffset",0)
    view_length=view.get("byteLength",-1)
    accessor_offset=acc.get("byteOffset",0)
    start=view_start+accessor_offset
    count=acc.get("count",-1)
    if (not isinstance(view_start,int) or not isinstance(view_length,int) or
        not isinstance(accessor_offset,int) or not isinstance(count,int) or
        view_start<0 or view_length<0 or accessor_offset<0 or count<0 or count>10_000_000 or
        stride<size*width or start%size or
        (count and start+(count-1)*stride+size*width>view_start+view_length) or
        view_start+view_length>len(binary)):
        raise ValueError("accessor data exceeds its bufferView bounds")
    out=[]
    for i in range(count):
        vals=struct.unpack_from("<"+fmt*width,binary,start+i*stride)
        if acc.get("normalized") and acc["componentType"]!=5126:
            maximum={5120:127,5121:255,5122:32767,5123:65535}[acc["componentType"]]
            vals=tuple(max(-1.0,v/maximum) if acc["componentType"] in (5120,5122) else v/maximum for v in vals)
        if not all(math.isfinite(float(x)) for x in vals): raise ValueError("non-finite accessor value")
        out.append(vals)
    return out

def triangles(indices,mode):
    if mode==4:
        if len(indices)%3: raise ValueError("triangle list index count is not divisible by three")
        return [tuple(indices[i:i+3]) for i in range(0,len(indices),3)]
    if mode==5:
        return [(indices[i+1],indices[i],indices[i+2]) if i%2 else (indices[i],indices[i+1],indices[i+2]) for i in range(len(indices)-2)]
    if mode==6: return [(indices[0],indices[i],indices[i+1]) for i in range(1,len(indices)-1)]
    raise ValueError(f"unsupported glTF primitive mode {mode}; only triangle list/strip/fan are exportable")

def build_package(vrm_path: Path, cif_path: Path, output: Path, max_triangles=20000, ram_budget=8*1024*1024, vram_budget=4*1024*1024):
    if not 1 <= max_triangles <= MAX_TRIANGLES or ram_budget <= 0 or vram_budget <= 0:
        raise ValueError("triangle, RAM and VRAM budgets must be positive and bounded")
    cif=json.loads(cif_path.read_text("utf-8"))
    if cif.get("format")!="CIF" or cif.get("version")!="1.0.0": raise ValueError("expected CIF 1.0.0")
    raw,doc,binary=read_glb(vrm_path)
    if cif.get("provenance",{}).get("source_sha256")!=hashlib.sha256(raw).hexdigest(): raise ValueError("CIF source hash does not match VRM input")
    coordinates=cif.get("coordinate_system",{})
    if coordinates.get("handedness")!="right" or coordinates.get("up")!="Y" or coordinates.get("forward")!="Z":
        raise ValueError("DCA1 currently requires right-handed Y-up Z-forward CIF coordinates")
    meters_per_unit=float(cif.get("units",{}).get("meters_per_unit",0))
    if not math.isfinite(meters_per_unit) or not 0 < meters_per_unit <= 1000:
        raise ValueError("invalid CIF meters_per_unit")
    exported=[]; report={"format":"DCA1","source_sha256":hashlib.sha256(raw).hexdigest(),"meshes":[],"unsupported":[]}
    if doc.get("textures"): report["unsupported"].append("texture atlas and PVR texture conversion are not implemented")
    if doc.get("skins"): report["unsupported"].append("skeleton hierarchy and skin-weight export are not implemented")
    if doc.get("animations"): report["unsupported"].append("animation baking is not implemented")
    for mi,mesh in enumerate(doc.get("meshes",[])):
        for pi,primitive in enumerate(mesh.get("primitives",[])):
            attrs=primitive.get("attributes",{})
            if "POSITION" not in attrs: raise ValueError("mesh primitive has no POSITION")
            if "JOINTS_0" in attrs or "WEIGHTS_0" in attrs:
                report["unsupported"].append("skinning attributes are preserved in source VRM but not emitted in DCA1")
            positions=accessor(doc,binary,attrs["POSITION"])
            normals=accessor(doc,binary,attrs["NORMAL"]) if "NORMAL" in attrs else [(0,1,0)]*len(positions)
            uvs=accessor(doc,binary,attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else [(0,0)]*len(positions)
            if primitive.get("indices") is None: source_indices=list(range(len(positions)))
            else:
                index_accessor=primitive["indices"]
                index_meta=doc["accessors"][index_accessor]
                if index_meta.get("type")!="SCALAR" or index_meta.get("componentType") not in (5121,5123,5125):
                    raise ValueError("indices must use an unsigned integer SCALAR accessor")
                source_indices=[int(x[0]) for x in accessor(doc,binary,index_accessor)]
            tris=triangles(source_indices,primitive.get("mode",4))
            if any(any(i<0 or i>=len(positions) for i in tri) for tri in tris): raise ValueError("triangle index outside vertex accessor")
            if len(tris)>max_triangles:
                step=len(tris)/max_triangles
                tris=[tris[int(i*step)] for i in range(max_triangles)]
            vertices=[];indices=[];lookup={}
            for tri in tris:
                for source in tri:
                    p=positions[source];n=normals[source];uv=uvs[source]
                    key=tuple(round(float(x),6) for x in (*p,*n,*uv))
                    idx=lookup.get(key)
                    if idx is None:
                        idx=len(vertices)
                        if idx>=MAX_VERTICES: raise ValueError("mesh exceeds 65535 unique vertices")
                        lookup[key]=idx
                        # 16.16 fixed positions; signed 1.15 normals; unsigned 0.16 UV.
                        meters=tuple(float(x)*meters_per_unit for x in p)
                        if any(not -32768.0 <= x < 32768.0 for x in meters):
                            raise ValueError("position exceeds signed 16.16 meter range")
                        qpos=tuple(round(x*65536) for x in meters)
                        qnorm=tuple(max(-32768,min(32767,round(float(x)*32767))) for x in n)
                        quv=tuple(max(0,min(65535,round(float(x)*65535))) for x in uv)
                        vertices.append(struct.pack("<3i3h2H",*qpos,*qnorm,*quv))
                    indices.append(idx)
            if len(indices)>MAX_TRIANGLES*3: raise ValueError("mesh index budget exceeded")
            name=str(mesh.get("name",f"mesh_{mi}"))[:63]
            exported.append((name.encode("utf-8")[:63].ljust(64,b"\0"),b"".join(vertices),struct.pack("<"+"H"*len(indices),*indices),len(vertices),len(indices)))
            report["meshes"].append({"name":name,"primitive":pi,"vertices":len(vertices),"triangles":len(indices)//3,"material":primitive.get("material")})
            if primitive.get("material") is not None: report["unsupported"].append("material shader translation pending for material index "+str(primitive["material"]))
            if "targets" in primitive: report["unsupported"].append("morph targets retained in source VRM but not yet baked/exported")
    if not exported: raise ValueError("VRM contains no exportable triangle primitives")
    table_size=len(exported)*80
    offset=16+table_size
    table=[];payload=[]
    for name,verts,inds,nv,ni in exported:
        vo=offset;payload.append(verts);offset+=len(verts)
        io=offset;payload.append(inds);offset+=len(inds)
        table.append(struct.pack("<64sIIII",name,nv,ni,vo,io))
    package=b"DCA1"+struct.pack("<HHII",1,0,len(exported),offset)+b"".join(table)+b"".join(payload)
    if len(package)>ram_budget: raise ValueError(f"package uses {len(package)} bytes, exceeding RAM budget {ram_budget}")
    # Textures are not packed in this stage; reserve the explicit VRAM budget in the report.
    report["memory"]={"package_bytes":len(package),"ram_budget":ram_budget,"vram_budget":vram_budget,"texture_bytes":0}
    report["sha256"]=hashlib.sha256(package).hexdigest()
    output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(package)
    output.with_suffix(output.suffix+".report.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n","utf-8")
    return report

def main():
    ap=argparse.ArgumentParser(description="Export validated Mazat VRM 1.0 mesh streams to DCA1")
    ap.add_argument("vrm",type=Path);ap.add_argument("cif",type=Path);ap.add_argument("-o","--output",type=Path,required=True)
    ap.add_argument("--max-triangles",type=int,default=20000);ap.add_argument("--ram-budget",type=int,default=8*1024*1024);ap.add_argument("--vram-budget",type=int,default=4*1024*1024)
    a=ap.parse_args()
    if not 1<=a.max_triangles<=MAX_TRIANGLES or min(a.ram_budget,a.vram_budget)<=0: ap.error("budgets must be positive and max triangles must be bounded")
    result=build_package(a.vrm,a.cif,a.output,a.max_triangles,a.ram_budget,a.vram_budget)
    print(json.dumps(result,sort_keys=True,indent=2))
if __name__=="__main__": main()
