import argparse
import json

from .export import decode


def main():
    parser = argparse.ArgumentParser(description="Inspect DCM1 LUT3 model")
    parser.add_argument("model_path", nargs="?")
    parser.add_argument("--model", dest="model_option")
    args = parser.parse_args()
    path = args.model_option or args.model_path
    if not path:
        parser.error("provide MODEL or --model MODEL")
    model = decode(open(path, "rb").read())
    print(json.dumps({
        "inputs": model.input_count,
        "gates": [
            {"truth_table": gate.truth_table, "inputs": gate.inputs}
            for gate in model.gates
        ],
        "outputs": model.outputs,
    }, indent=2))


if __name__ == "__main__":
    main()
