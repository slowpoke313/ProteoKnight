#!/usr/bin/env python3
"""Compare primary E7 recomputed TSV metrics with archived reference tables."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(); p.add_argument('out',type=Path); a=p.parse_args()
    for split in ['validation','test']:
        for name in ['class_length.tsv','cell_intervals.tsv','pvp_minus_non_pvp.tsv','unique_sequence_sensitivity.tsv','overall.tsv']:
            r=pd.read_csv(ROOT/'results/E7/results'/split/name,sep='\t')
            n=pd.read_csv(a.out/'results'/split/name,sep='\t')
            if list(r.columns)!=list(n.columns) or r.shape!=n.shape: raise ValueError(f'Shape mismatch {split}/{name}')
            for c in r:
                if pd.api.types.is_numeric_dtype(r[c]):
                    if not np.allclose(r[c].astype(float),n[c].astype(float),rtol=1e-7,atol=1e-10,equal_nan=True): raise ValueError(f'Numeric mismatch {split}/{name}/{c}')
                elif not r[c].fillna('NA').equals(n[c].fillna('NA')): raise ValueError(f'Label mismatch {split}/{name}/{c}')
            print(f'PASS {split}/{name}')
if __name__=='__main__': main()
