import struct,zlib
from .model import Gate,LogicModel
HEADER=struct.Struct("<4sHHIIIIII");GATE=struct.Struct("<BIII")
def encode(m):
 m.validate();p=b"".join(GATE.pack(g.truth_table,*g.inputs) for g in m.gates)+b"".join(struct.pack("<I",r) for r in m.outputs)
 return HEADER.pack(b"DCM1",1,1,m.input_count,len(m.gates),len(m.outputs),len(p),zlib.crc32(p)&0xffffffff,0)+p
def decode(data):
 if len(data)<HEADER.size:raise ValueError("truncated DCM1 header")
 magic,v,a,ni,ng,no,size,crc,flags=HEADER.unpack_from(data)
 if (magic,v,a,flags)!=(b"DCM1",1,1,0):raise ValueError("unsupported DCM1 logic header")
 if not 1<=ni<=3 or not 1<=no<=32 or ng>100000:raise ValueError("DCM1 counts outside limits")
 expected=ng*GATE.size+no*4
 if size!=expected or len(data)!=HEADER.size+size:raise ValueError("DCM1 payload length mismatch")
 p=data[HEADER.size:]
 if zlib.crc32(p)&0xffffffff!=crc:raise ValueError("DCM1 checksum mismatch")
 gates=[]
 for i in range(ng):
  tt,x,y,z=GATE.unpack_from(p,i*GATE.size);gates.append(Gate(tt,(x,y,z)))
 off=ng*GATE.size;outs=[struct.unpack_from("<I",p,off+i*4)[0] for i in range(no)]
 m=LogicModel(ni,gates,outs);m.validate();return m
