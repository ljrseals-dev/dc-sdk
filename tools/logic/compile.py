import argparse,sys
from .export import decode,encode
def main():
 p=argparse.ArgumentParser(description="Validate and re-export DCM1 model");p.add_argument("input");p.add_argument("output");a=p.parse_args()
 try:open(a.output,"wb").write(encode(decode(open(a.input,"rb").read())));print("PASS deterministic DCM1 export");return 0
 except (OSError,ValueError) as e:print(f"compile.py: error: {e}",file=sys.stderr);return 2
if __name__=="__main__":raise SystemExit(main())
