"""Explicit training and final evaluation entry points."""

import argparse

from datadna.evaluation.evaluate import frozen_test, train

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "register", "test"])
    parser.add_argument("--embeddings", action="store_true")
    args = parser.parse_args()
    if args.action == "train":
        train(args.embeddings)
    elif args.action == "register":
        from datadna.registry.release import publish

        publish()
    else:
        frozen_test()
