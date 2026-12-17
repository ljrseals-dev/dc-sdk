#!/usr/bin/env python3
import argparse,hashlib,json,platform,random,sys,time
from pathlib import Path
if __package__ in (None,""):
 root=str(Path(__file__).resolve().parents[2]); script_dir=str(Path(__file__).resolve().parent)
 if script_dir in sys.path:sys.path.remove(script_dir)
 sys.path.insert(0,root)
 from tools.logic.dataset import load_dataset
 from tools.logic.optimizer import fit
 from tools.logic.export import encode
else:
 from .dataset import load_dataset
 from .optimizer import fit
 from .export import encode
def main(argv=None):
 p=argparse.ArgumentParser(description="Train Boolean LUT3 network and export DCM1")
 p.add_argument("--dataset",required=True);p.add_argument("--epochs",type=int,default=100);p.add_argument("--batch-size",type=int,default=32);p.add_argument("--seed",type=int,default=42);p.add_argument("--output",required=True);p.add_argument("--validation-fraction",type=float,default=.25);a=p.parse_args(argv)
 if a.epochs<1 or a.batch_size<1 or not 0<=a.validation_fraction<1:p.error("invalid epochs, batch size or validation fraction")
 start=time.time()
 try:
  ds=load_dataset(a.dataset);random.seed(a.seed);m,h=fit(ds,a.seed,a.validation_fraction);blob=encode(m);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(blob);r=h[-1]
  manifest={"script_version":"DC-ML-09.1","git_commit":None,"dataset_sha256":hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest(),"model_sha256":hashlib.sha256(blob).hexdigest(),"seed":a.seed,"epochs_requested":a.epochs,"epochs_executed":1,"batch_size":a.batch_size,"optimizer":"exhaustive-256-LUT3-per-output","topology":{"inputs":m.input_count,"gates":len(m.gates),"outputs":len(m.outputs)},"training_accuracy":r["train"]["accuracy"],"validation_accuracy":r["validation"]["accuracy"],"duration_seconds":round(time.time()-start,6),"python":platform.python_version(),"dependencies":"stdlib"}
  out.with_suffix(out.suffix+".manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n");print(json.dumps({"model":str(out),"metrics":r},sort_keys=True));return 0
 except (OSError,ValueError) as e:print(f"train.py: error: {e}",file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
