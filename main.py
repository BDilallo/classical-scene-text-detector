import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from textdet.ablation import run_ablation  
from textdet.config import load_config  
from textdet.io.dataset import SETS  
from textdet.pipeline.detector import TextDetector  
from textdet.runs import check, predict, score  

# Classical scene-text detector on Total-Text: every command runs from here.
#
# Run from the project folder:
#     python main.py standard-run                   main results on Test
#     python main.py check [--set S]                scoring code vs ground truth: must be 1.0
#     python main.py detect [--set S] [--debug N]   classical detector, scored
#     python main.py ablation [--set S]             26-variant ablation table
#
# S = dev50 | val | test (default test)

CONFIG = ROOT / "configs" / "default.yaml"
CLASSICAL_NAME = "classical"
STANDARD_DEBUG = 8  # debug images saved by standard-run (first 8 Test images)


def detect(set_name, n_debug=0):
    predict(TextDetector(load_config(CONFIG)), CLASSICAL_NAME, set_name, n_debug)
    score(CLASSICAL_NAME, set_name)


def ablation(set_name):
    run_ablation(load_config(CONFIG), set_name)


# Check the scoring first, so a broken evaluation stops the run early.
def standard_run():
    check("test")
    detect("test", STANDARD_DEBUG)
    ablation("test")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", metavar="command")

    commands.add_parser("standard-run", help="check, detect --debug 8 and ablation, all on Test")
    for name, help_text in [("check", "score the ground truth against itself (must be 1.0)"),
                            ("detect", "run and score the classical detector"),
                            ("ablation", "run the ablation table")]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--set", default="test", choices=SETS)
        if name == "detect":
            sub.add_argument("--debug", type=int, default=0, metavar="N",
                             help="save per-stage images for the first N images")
    args = parser.parse_args()

    if args.command == "standard-run":
        standard_run()
    elif args.command == "check":
        check(args.set)
    elif args.command == "detect":
        detect(args.set, args.debug)
    elif args.command == "ablation":
        ablation(args.set)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
