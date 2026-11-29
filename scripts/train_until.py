"""Compatibility entry point for the train-until command."""

import sys

from experiment.cli import main as experiment_main


def main():
    experiment_main(["train-until", *sys.argv[1:]])


if __name__ == "__main__":
    main()
