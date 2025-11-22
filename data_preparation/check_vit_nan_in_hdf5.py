"""Check which samples have NaN in ViT features in HDF5"""

import h5py
import numpy as np
import pandas as pd

h5_file = h5py.File('./data/noxi_dataset.h5', 'r')

sample_list_df = pd.read_csv('./data/sample_list.csv')
sample_list = sample_list_df.iloc[:, 1].values

print("Samples with NaN in ViT features:")
print("="*80)

nan_samples = []

for sample_name in sample_list:
    sample_group = h5_file[sample_name]

    for role in ['expert', 'novice']:
        role_group = sample_group[role]

        vit_logits = role_group['vit_logits'][:]
        vit_cls = role_group['vit_cls_token'][:]

        if np.any(np.isnan(vit_logits)) or np.any(np.isnan(vit_cls)):
            nan_indices = np.where(np.any(np.isnan(vit_logits), axis=1))[0]
            total_len = len(vit_logits)

            nan_samples.append({
                'sample': sample_name,
                'role': role,
                'nan_count': len(nan_indices),
                'total_len': total_len,
                'first_nan': nan_indices[0] if len(nan_indices) > 0 else None,
                'last_nan': nan_indices[-1] if len(nan_indices) > 0 else None
            })

            print(f"{sample_name} ({role}): {len(nan_indices)}/{total_len} frames have NaN")
            print(f"  First NaN at index: {nan_indices[0] if len(nan_indices) > 0 else 'N/A'}")
            print(f"  Last NaN at index: {nan_indices[-1] if len(nan_indices) > 0 else 'N/A'}")

h5_file.close()

print(f"\n{'='*80}")
print(f"Total: {len(nan_samples)} samples with NaN in ViT features")

# Check if these are the "middle NaN" samples from earlier
print(f"\n{'='*80}")
print("Checking against earlier analysis...")

vit_analysis = pd.read_csv('./data/vit_nan_analysis.csv')
middle_nans = vit_analysis[vit_analysis['location'] == 'middle']

print(f"Samples with 'middle' NaN from earlier analysis: {len(middle_nans)}")
print("\nThese samples:")
for idx, row in middle_nans.iterrows():
    print(f"  {row['sample']} ({row['role']})")
