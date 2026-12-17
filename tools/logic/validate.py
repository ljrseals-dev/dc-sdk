import argparse,sys
from .dataset import load_dataset
from .export import decode
def main():
 p=argparse.ArgumentParser(description="Validate Boolean dataset or DCM1 model");p.add_argument("path");p.add_argument("--model",action="store_true");a=p.parse_args()
 try:
  if a.model:m=decode(open(a.path,"rb").read());print(f"PASS DCM1 inputs={m.input_count} gates={len(m.gates)}")
  else:d=load_dataset(a.path);print(f"PASS dataset samples={len(d['samples'])}")
  return 0
 except (OSError,ValueError) as e:print(f"validate.py: error: {e}",file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
