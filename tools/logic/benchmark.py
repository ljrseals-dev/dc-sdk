import argparse
import time

from .export import decode


def main():
    parser = argparse.ArgumentParser(description="Host Python inference benchmark only")
    parser.add_argument("model_path", nargs="?")
    parser.add_argument("--model", dest="model_option")
    parser.add_argument("--iterations", type=int, default=100000)
    args = parser.parse_args()
    path = args.model_option or args.model_path
    if not path:
        parser.error("provide MODEL or --model MODEL")
    if args.iterations < 1:
        parser.error("iterations must be positive")
    model = decode(open(path, "rb").read())
    inputs = [0] * model.input_count
    started = time.perf_counter()
    for _ in range(args.iterations):
        model.evaluate(inputs)
    duration = time.perf_counter() - started
    print(
        f"host_python_inferences={args.iterations} seconds={duration:.6f} "
        f"per_second={args.iterations / duration:.1f}"
    )


if __name__ == "__main__":
    main()
