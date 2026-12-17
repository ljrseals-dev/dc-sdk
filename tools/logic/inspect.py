import argparse,json
from .export import decode
def main():
 p=argparse.ArgumentParser(description="Inspect DCM1 LUT3 model");p.add_argument("model");m=decode(open(p.parse_args().model,"rb").read());print(json.dumps({"inputs":m.input_count,"gates":[{"truth_table":g.truth_table,"inputs":g.inputs} for g in m.gates],"outputs":m.outputs},indent=2))
if __name__=="__main__":main()
