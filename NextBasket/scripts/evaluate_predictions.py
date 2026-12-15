"""Evaluate a model's JSONL output with the shared frozen protocol."""
import argparse
from stage2_io import ROOT, dump, sha, recommendation_truth, search_truth
from evaluation import read_predictions, evaluate_recommendation, evaluate_search

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['recommendation', 'search'], required=True)
    parser.add_argument('--split', choices=['train', 'validation'], default='validation')
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    model, predictions = read_predictions(args.predictions, args.task, args.split)
    if args.task == 'recommendation':
        truth, catalog, _ = recommendation_truth(args.split)
        result = evaluate_recommendation(truth, predictions, catalog)
    else:
        truth, _, _ = search_truth(args.split)
        result = evaluate_search(truth, predictions)
    result.update(task=args.task, split=args.split, model=model,
        prediction_sha256=sha(args.predictions), protocol_sha256=sha(ROOT / 'configs/stage2.json'))
    dump(args.output, result)
    print(result['metrics'])

if __name__ == '__main__':
    main()
