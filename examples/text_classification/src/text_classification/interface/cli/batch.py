import argparse

from ...application.batch import run_batch
from ...bootstrap.factory import build_batch_container
from ...bootstrap.settings import AppSettings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch prediction using MODEL_URI.")
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    with build_batch_container(AppSettings(), args.source, args.destination) as container:
        run_batch(container.predictor, container.reader, container.writer, args.batch_size)


if __name__ == "__main__":
    main()
