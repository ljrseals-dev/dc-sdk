import json
MAX_BYTES=16*1024*1024
def load_dataset(path):
 with open(path,"rb") as f:raw=f.read(MAX_BYTES+1)
 if len(raw)>MAX_BYTES:raise ValueError("dataset exceeds 16 MiB")
 try:o=json.loads(raw.decode("utf-8"))
 except (UnicodeDecodeError,json.JSONDecodeError) as e:raise ValueError("invalid UTF-8 JSON") from e
 if not isinstance(o,dict) or o.get("format")!="DC-ML-LOGIC-DATASET-1":raise ValueError("unsupported dataset format")
 iw,ow=o.get("input_width"),o.get("output_width")
 if type(iw)is not int or not 1<=iw<=3 or type(ow)is not int or not 1<=ow<=32:raise ValueError("width outside supported limits")
 meta=o.get("metadata",{})
 if not isinstance(meta,dict) or any(not isinstance(k,str) or not isinstance(v,(str,int,float,bool)) for k,v in meta.items()):raise ValueError("metadata must contain scalar values")
 ss=o.get("samples")
 if not isinstance(ss,list) or not ss or len(ss)>1000000:raise ValueError("samples must be non-empty and bounded")
 clean=[]
 for n,s in enumerate(ss):
  if not isinstance(s,dict) or "input" not in s or "output" not in s:raise ValueError(f"sample {n}: missing input/output")
  x,y=s["input"],s["output"]
  if not isinstance(x,list) or len(x)!=iw or any(type(v)is not int or v not in (0,1) for v in x):raise ValueError(f"sample {n}: invalid input")
  if not isinstance(y,list) or len(y)!=ow or any(type(v)is not int or v not in (0,1) for v in y):raise ValueError(f"sample {n}: invalid output")
  if "label" in s and not isinstance(s["label"],(str,int,float,bool)):raise ValueError(f"sample {n}: invalid label")
  clean.append((tuple(x),tuple(y)))
 return {"input_width":iw,"output_width":ow,"samples":clean,"metadata":meta}
