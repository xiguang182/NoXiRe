import pickle
import numpy as np
import pandas as pd
from pathlib import Path

def interpolate_nan_values(arr):
    """
    Interpolate NaN values in a 1D array using linear interpolation.
    Also handles edge cases (NaN at start or end).
    """
    if not np.any(np.isnan(arr)):
        return arr  # No NaN, return as is

    # Create a copy to avoid modifying original
    result = arr.copy()

    # Create pandas Series for easy interpolation
    series = pd.Series(result)

    # Interpolate NaN values
    # method='linear' for middle values
    # fill_value='extrapolate' for edges (if NaN at start/end)
    series = series.interpolate(method='linear', limit_direction='both')

    # If still have NaN (e.g., all NaN), forward fill then backward fill
    if series.isna().any():
        series = series.fillna(method='ffill').fillna(method='bfill')

    # If STILL have NaN (entire array was NaN), fill with 0.5 (neutral engagement)
    if series.isna().any():
        series = series.fillna(0.5)

    return series.values

def fix_label_pkl():
    """
    Load label.pkl, interpolate NaN values, and save as label_fixed.pkl
    """
    print("="*80)
    print("FIXING NaN VALUES IN LABEL.PKL")
    print("="*80)

    # Load original labels
    print("\nLoading label.pkl...")
    with open('./data/label.pkl', 'rb') as f:
        label_data = pickle.load(f)

    print(f"Total samples: {len(label_data)}")

    # Track changes
    fixed_count = 0
    fix_details = []

    # Process each sample
    fixed_data = []
    for idx, (exp_labels, nov_labels) in enumerate(label_data):
        exp_fixed = exp_labels.copy()
        nov_fixed = nov_labels.copy()

        exp_had_nan = np.any(np.isnan(exp_labels))
        nov_had_nan = np.any(np.isnan(nov_labels))

        # Interpolate if needed
        if exp_had_nan:
            exp_nan_count = np.isnan(exp_labels).sum()
            exp_fixed = interpolate_nan_values(exp_labels)
            fixed_count += 1
            fix_details.append({
                'sample_idx': idx,
                'role': 'expert',
                'original_nan_count': exp_nan_count,
                'total_length': len(exp_labels),
                'percentage': 100 * exp_nan_count / len(exp_labels)
            })

        if nov_had_nan:
            nov_nan_count = np.isnan(nov_labels).sum()
            nov_fixed = interpolate_nan_values(nov_labels)
            fixed_count += 1
            fix_details.append({
                'sample_idx': idx,
                'role': 'novice',
                'original_nan_count': nov_nan_count,
                'total_length': len(nov_labels),
                'percentage': 100 * nov_nan_count / len(nov_labels)
            })

        fixed_data.append((exp_fixed, nov_fixed))

    print(f"\n--- Fixes Applied ---")
    print(f"Total samples fixed: {fixed_count}")

    if fix_details:
        print(f"\nDetails of fixes:")
        for detail in fix_details:
            print(f"  Sample {detail['sample_idx']} ({detail['role']}): "
                  f"{detail['original_nan_count']}/{detail['total_length']} NaN "
                  f"({detail['percentage']:.2f}%) → interpolated")

    # Verify no NaN remains
    print(f"\n--- Verification ---")
    remaining_nan = 0
    for idx, (exp, nov) in enumerate(fixed_data):
        if np.any(np.isnan(exp)) or np.any(np.isnan(nov)):
            remaining_nan += 1
            print(f"WARNING: Sample {idx} still has NaN!")

    if remaining_nan == 0:
        print("✅ All NaN values successfully interpolated!")
    else:
        print(f"❌ {remaining_nan} samples still have NaN values")

    # Save fixed version
    output_path = './data/label_fixed.pkl'
    print(f"\nSaving to {output_path}...")
    with open(output_path, 'wb') as f:
        pickle.dump(fixed_data, f)

    print("✅ Saved successfully!")

    # Show before/after examples
    if fix_details:
        print(f"\n--- Before/After Examples ---")
        # Show first fixed sample
        first_fix = fix_details[0]
        sample_idx = first_fix['sample_idx']
        role = first_fix['role']

        orig_exp, orig_nov = label_data[sample_idx]
        fixed_exp, fixed_nov = fixed_data[sample_idx]

        if role == 'expert':
            orig = orig_exp
            fixed = fixed_exp
        else:
            orig = orig_nov
            fixed = fixed_nov

        # Find NaN indices in original
        nan_indices = np.where(np.isnan(orig))[0]

        print(f"\nSample {sample_idx} ({role}):")
        print(f"  NaN indices: {nan_indices}")

        # Show values around first NaN
        if len(nan_indices) > 0:
            nan_idx = nan_indices[0]
            start = max(0, nan_idx - 2)
            end = min(len(orig), nan_idx + 3)

            print(f"\n  Context around first NaN (index {nan_idx}):")
            print(f"    Indices: {list(range(start, end))}")
            print(f"    Original: {orig[start:end]}")
            print(f"    Fixed:    {fixed[start:end]}")

    return fixed_data

if __name__ == '__main__':
    fixed_data = fix_label_pkl()

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("\nOriginal file: ./data/label.pkl (preserved)")
    print("Fixed file: ./data/label_fixed.pkl (created)")
    print("\nNext steps:")
    print("  1. Verify the fixed labels are correct")
    print("  2. Use label_fixed.pkl for creating the HDF5 dataset")
