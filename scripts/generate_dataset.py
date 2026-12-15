"""Generate case-split transient samples for G3."""
import argparse
from pathlib import Path
from reactor_ml.dataset import generate_from_files

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-config',default='configs/baseline.toml')
    parser.add_argument('--dataset-config',default='configs/dataset.toml')
    parser.add_argument('--csv',default='data/generated/g3_transient_samples.csv')
    parser.add_argument('--metadata',default='data/generated/g3_transient_samples.metadata.json')
    args=parser.parse_args()
    metadata=generate_from_files(args.model_config,args.dataset_config,args.csv,args.metadata)
    print(f"Generated {metadata['row_count']} rows from {metadata['case_count']} cases.")
    print('Cases by split: '+', '.join(f"{k}={v}" for k,v in metadata['split_case_counts'].items()))
    print(f"CSV: {Path(args.csv)}")
    print(f"Metadata: {Path(args.metadata)}")

if __name__=='__main__': main()
