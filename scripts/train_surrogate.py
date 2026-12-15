"""Train the MLP surrogate, show live epoch progress, and evaluate the test split."""
import argparse
from pathlib import Path
from reactor_ml.surrogate import train_and_evaluate

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default='data/generated/g3_transient_samples.csv')
    parser.add_argument('--metadata',default='data/generated/g3_transient_samples.metadata.json')
    parser.add_argument('--config',default='configs/training.toml')
    parser.add_argument('--output-dir',default=None)
    args=parser.parse_args()
    if args.output_dir is None:
        import tomllib
        with open(args.config,'rb') as f: args.output_dir=tomllib.load(f)['output']['output_dir']
    result=train_and_evaluate(args.data,args.metadata,args.config,args.output_dir)
    print('G3 development comparison (original test split):')
    for target,metrics in result['test_metrics']['mlp'].items():
        print(f"  {target}: RMSE={metrics['rmse']:.6g}, MAE={metrics['mae']:.6g}, increment R2={result['test_metrics']['mlp_transient_delta'][target]['r2']:.5f}")
    print(f"Plots: {Path(args.output_dir)/'plots'}")

if __name__=='__main__': main()
