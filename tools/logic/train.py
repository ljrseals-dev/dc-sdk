#!/usr/bin/env python3
import argparse,hashlib,json,platform,sys,time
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
 p=argparse.ArgumentParser(description="Train a multi-gate Boolean LUT3 DAG and export DCM1")
 p.add_argument("--dataset",required=True)
 p.add_argument("--epochs",type=int,default=100)
 p.add_argument("--batch-size",type=int,default=32)
 p.add_argument("--seed",type=int,default=42)
 p.add_argument("--output",required=True)
 p.add_argument("--validation-fraction",type=float,default=.25)
 p.add_argument("--hidden-gates",type=int,default=2)
 p.add_argument("--patience",type=int,default=15)
 a=p.parse_args(argv)
 if a.epochs<1 or a.batch_size<1 or not 0<=a.validation_fraction<1 or a.hidden_gates<0 or a.patience<1:
  p.error("invalid epochs, batch size, validation fraction, hidden gates or patience")
 start=time.time()
 try:
  ds=load_dataset(a.dataset)
  model,history=fit(ds,seed=a.seed,validation_fraction=a.validation_fraction,
                    epochs=a.epochs,batch_size=a.batch_size,
                    hidden_gates=a.hidden_gates,patience=a.patience)
  blob=encode(model)
  out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(blob)
  last=history[-1]
  manifest={"script_version":"DC-ML-10.0","git_commit":None,
   "dataset_sha256":hashlib.sha256(Path(a.dataset).read_bytes()).hexdigest(),
   "model_sha256":hashlib.sha256(blob).hexdigest(),"seed":a.seed,
   "epochs_requested":a.epochs,"epochs_executed":len(history),
   "batch_size":a.batch_size,"hidden_gates":a.hidden_gates,
   "optimizer":"seeded-mini-batch-LUT3-coordinate-descent",
   "topology":{"inputs":model.input_count,"gates":len(model.gates),"outputs":len(model.outputs)},
   "training":last["train"],"validation":last["validation"],
   "duration_seconds":round(time.time()-start,6),
   "python":platform.python_version(),"dependencies":"stdlib"}
  out.with_suffix(out.suffix+".manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
  print(json.dumps({"model":str(out),"epochs_executed":len(history),
                    "metrics":last,"manifest":str(out.with_suffix(out.suffix+".manifest.json"))},sort_keys=True))
  return 0
 except (OSError,ValueError) as e:
  print(f"train.py: error: {e}",file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
