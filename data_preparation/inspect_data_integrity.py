import pickle
import numpy as np
import pandas as pd
from pathlib import Path

def inspect_pkl_files():
    """Inspect the integrity of existing pkl files"""

    print("="*80)
    print("INSPECTING OPENFACE.PKL")
    print("="*80)

    # Load openface.pkl
    with open('./data/openface.pkl', 'rb') as f:
        openface_data = pickle.load(f)

    print(f"\nTotal samples: {len(openface_data)}")
    print(f"Data structure: List of {len(openface_data)} tuples (expert, novice)")

    # Check first sample
    exp_sample, nov_sample = openface_data[0]
    print(f"\nFirst sample structure:")
    print(f"  Expert keys: {exp_sample.keys()}")
    print(f"  Novice keys: {nov_sample.keys()}")

    print(f"\nFirst sample shapes:")
    for key in exp_sample.keys():
        print(f"  Expert {key}: {exp_sample[key].shape}, dtype: {exp_sample[key].dtype}")
        print(f"  Novice {key}: {nov_sample[key].shape}, dtype: {nov_sample[key].dtype}")

    # Check for NaN values
    print(f"\n--- NaN Analysis for OpenFace Data ---")
    nan_stats = {}
    for idx, (exp, nov) in enumerate(openface_data):
        for role, data in [('expert', exp), ('novice', nov)]:
            for key in data.keys():
                nan_count = np.isnan(data[key]).sum()
                if nan_count > 0:
                    if key not in nan_stats:
                        nan_stats[key] = []
                    nan_stats[key].append({
                        'sample_idx': idx,
                        'role': role,
                        'nan_count': nan_count,
                        'total_elements': data[key].size,
                        'percentage': 100 * nan_count / data[key].size
                    })

    if nan_stats:
        print("\nNaN values found:")
        for key, stats in nan_stats.items():
            print(f"\n  {key}:")
            for stat in stats[:5]:  # Show first 5 occurrences
                print(f"    Sample {stat['sample_idx']} ({stat['role']}): "
                      f"{stat['nan_count']}/{stat['total_elements']} "
                      f"({stat['percentage']:.2f}%)")
            if len(stats) > 5:
                print(f"    ... and {len(stats)-5} more samples with NaN values")
    else:
        print("\nNo NaN values found in OpenFace data!")

    # Check length consistency
    print(f"\n--- Length Consistency Check ---")
    length_issues = []
    for idx, (exp, nov) in enumerate(openface_data):
        exp_lens = {k: len(v) for k, v in exp.items()}
        nov_lens = {k: len(v) for k, v in nov.items()}

        # Check if all features have same length within expert/novice
        if len(set(exp_lens.values())) > 1:
            length_issues.append(f"Sample {idx} expert: inconsistent lengths {exp_lens}")
        if len(set(nov_lens.values())) > 1:
            length_issues.append(f"Sample {idx} novice: inconsistent lengths {nov_lens}")

    if length_issues:
        print("\nLength inconsistencies found:")
        for issue in length_issues[:10]:
            print(f"  {issue}")
    else:
        print("\nAll features have consistent lengths within samples!")

    print("\n" + "="*80)
    print("INSPECTING LABEL.PKL")
    print("="*80)

    # Load label.pkl
    with open('./data/label.pkl', 'rb') as f:
        label_data = pickle.load(f)

    print(f"\nTotal samples: {len(label_data)}")
    print(f"Data structure: List of {len(label_data)} tuples (expert_labels, novice_labels)")

    # Check first sample
    exp_labels, nov_labels = label_data[0]
    print(f"\nFirst sample:")
    print(f"  Expert labels shape: {exp_labels.shape}, dtype: {exp_labels.dtype}")
    print(f"  Novice labels shape: {nov_labels.shape}, dtype: {nov_labels.dtype}")
    print(f"  Expert labels unique values: {np.unique(exp_labels)}")
    print(f"  Novice labels unique values: {np.unique(nov_labels)}")

    # Check for NaN in labels
    print(f"\n--- NaN Analysis for Labels ---")
    label_nan_count = 0
    for idx, (exp, nov) in enumerate(label_data):
        exp_nans = np.isnan(exp).sum() if exp.dtype in [np.float32, np.float64] else 0
        nov_nans = np.isnan(nov).sum() if nov.dtype in [np.float32, np.float64] else 0

        if exp_nans > 0 or nov_nans > 0:
            print(f"Sample {idx}: Expert NaNs: {exp_nans}, Novice NaNs: {nov_nans}")
            label_nan_count += 1

    if label_nan_count == 0:
        print("No NaN values found in labels!")

    # Check length alignment between openface and labels
    print("\n" + "="*80)
    print("CHECKING ALIGNMENT BETWEEN OPENFACE AND LABELS")
    print("="*80)

    alignment_issues = []
    for idx in range(len(openface_data)):
        exp_of, nov_of = openface_data[idx]
        exp_label, nov_label = label_data[idx]

        exp_of_len = len(exp_of['face'])
        nov_of_len = len(nov_of['face'])
        exp_label_len = len(exp_label)
        nov_label_len = len(nov_label)

        if exp_of_len != exp_label_len:
            alignment_issues.append(
                f"Sample {idx} expert: OpenFace length {exp_of_len} != Label length {exp_label_len}"
            )
        if nov_of_len != nov_label_len:
            alignment_issues.append(
                f"Sample {idx} novice: OpenFace length {nov_of_len} != Label length {nov_label_len}"
            )

    if alignment_issues:
        print(f"\nAlignment issues found in {len(alignment_issues)} cases:")
        for issue in alignment_issues[:10]:
            print(f"  {issue}")
        if len(alignment_issues) > 10:
            print(f"  ... and {len(alignment_issues)-10} more issues")
    else:
        print("\nAll samples are properly aligned!")

    return {
        'openface_samples': len(openface_data),
        'label_samples': len(label_data),
        'nan_in_openface': len(nan_stats) > 0,
        'alignment_issues': len(alignment_issues)
    }

if __name__ == '__main__':
    results = inspect_pkl_files()

    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"OpenFace samples: {results['openface_samples']}")
    print(f"Label samples: {results['label_samples']}")
    print(f"NaN values in OpenFace: {'Yes' if results['nan_in_openface'] else 'No'}")
    print(f"Alignment issues: {results['alignment_issues']}")
