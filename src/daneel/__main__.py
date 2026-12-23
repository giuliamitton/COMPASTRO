import argparse
from pathlib import Path
from datetime import datetime, timezone

from daneel.detection import TransitModel
from daneel.parameters import Parameters
from daneel.detection import RandomForest
from daneel.detection import CNN
from daneel.dream import Dream
from daneel.atmosphere import RetrievalClass
from daneel.atmosphere import Model


def main():
    parser = argparse.ArgumentParser(description="Model and analyse exoplanet transits.")

    parser.add_argument(
        "-i",
        "--input",
        dest="input_file",
        type=str,
        required=True,
        help="Input par file to pass",
    )

    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("-t", "--transit", action="store_true", help="Plot a transit light curve")

    actions.add_argument("-d", "--detect", action="store_true", help="Run exoplanet detection")
    parser.add_argument("classifier", nargs="?", help="Sub-command or classifier like rf")
    actions.add_argument("--dream", action="store_true", help="Train a GAN and generate synthetic transit light curves")
    actions.add_argument("-a", "--atmosphere", action="store_true", help="Run atmospheric characterisation")
    parser.add_argument("-o", "--output", default='lc.png', help="Output image for transit")

    args = parser.parse_args()

    """Launch Daneel"""
    start = datetime.now(timezone.utc)

    input_pars = Parameters(args.input_file).params

    if args.transit:
        transit = TransitModel(input_pars['transit'])
        transit.run(args.output)
    elif args.detect and args.classifier == 'rf':
        random_forest = RandomForest(input_pars['randomforest'])
        random_forest.run()
    elif args.detect and args.classifier == 'cnn':
        cnn = CNN(input_pars['cnn'])
        cnn.run()
    elif args.dream:
        dream = Dream(input_pars['dream'], base_dir=Path(args.input_file).parent)
        dream.run()
    elif args.atmosphere and args.classifier == 'retrieve':
        retrieve = RetrievalClass(input_pars['retrieval'])
        retrieve.run(input_pars['retrieval']['Output file'])
    elif args.atmosphere and args.classifier =='model':
        model = Model(input_pars['model'])
        model.run()
        

    finish = datetime.now(timezone.utc)
    print(f"Daneel completed in {(finish - start).total_seconds():.2f}s")


if __name__ == "__main__":
    main()
