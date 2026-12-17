import argparse,time
from .export import decode
def main():
 p=argparse.ArgumentParser(description="Host Python inference benchmark only");p.add_argument("model");p.add_argument("--iterations",type=int,default=100000);a=p.parse_args()
 if a.iterations<1:p.error("iterations must be positive")
 m=decode(open(a.model,"rb").read());x=[0]*m.input_count;t=time.perf_counter()
 for _ in range(a.iterations):m.evaluate(x)
 dt=time.perf_counter()-t;print(f"host_python_inferences={a.iterations} seconds={dt:.6f} per_second={a.iterations/dt:.1f}")
if __name__=="__main__":main()
