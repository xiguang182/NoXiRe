"""
Verify that expert and novice data are properly synchronized.

Since expert and novice are recorded simultaneously with two cameras,
they MUST have the same number of frames for each sample.
"""

import h5py
import pandas as pd
import numpy as np

def verify_expert_novice_sync():
    """Verify expert and novice have same frame counts"""

    print("="*80)
    print("VERIFYING EXPERT/NOVICE SYNCHRONIZATION")
    print("="*80)

    # Load sample list
    sample_list_df = pd.read_csv('./data/sample_list.csv')
    sample_list = sample_list_df.iloc[:, 1].values

    # Open HDF5
    h5_file = h5py.File('./data/noxi_dataset.h5', 'r')

    print(f"\nTotal samples: {len(sample_list)}")

    # Check synchronization
    mismatches = []
    matched = []

    for sample_name in sample_list:
        sample_group = h5_file[sample_name]

        expert_group = sample_group['expert']
        novice_group = sample_group['novice']

        # Get frame counts
        exp_len = len(expert_group['engagement'])
        nov_len = len(novice_group['engagement'])

        if exp_len != nov_len:
            diff = abs(exp_len - nov_len)
            mismatches.append({
                'sample': sample_name,
                'expert_frames': exp_len,
                'novice_frames': nov_len,
                'difference': diff,
                'percentage': 100 * diff / max(exp_len, nov_len)
            })
        else:
            matched.append({
                'sample': sample_name,
                'frames': exp_len
            })

    h5_file.close()

    # Report results
    print(f"\n--- Synchronization Check Results ---")
    print(f"Matched (expert == novice): {len(matched)}/{len(sample_list)}")
    print(f"Mismatched: {len(mismatches)}/{len(sample_list)}")

    if mismatches:
        print(f"\n⚠️  WARNING: Found {len(mismatches)} samples with frame count mismatch!")
        print(f"\nThis suggests expert and novice data may be from different sources.")
        print(f"\nMismatched samples:")
        print(f"{'Sample':<35} {'Expert':>10} {'Novice':>10} {'Diff':>8} {'% Diff':>8}")
        print("-" * 80)

        for m in mismatches:
            print(f"{m['sample']:<35} {m['expert_frames']:>10} {m['novice_frames']:>10} "
                  f"{m['difference']:>8} {m['percentage']:>7.2f}%")

        # Statistics
        diffs = [m['difference'] for m in mismatches]
        print(f"\nDifference statistics:")
        print(f"  Min: {min(diffs)} frames")
        print(f"  Max: {max(diffs)} frames")
        print(f"  Mean: {np.mean(diffs):.1f} frames")
        print(f"  Median: {np.median(diffs):.1f} frames")

    else:
        print(f"\n✅ All samples have matching expert/novice frame counts!")
        print(f"\nFrame count statistics:")
        frame_counts = [m['frames'] for m in matched]
        print(f"  Min: {min(frame_counts)} frames")
        print(f"  Max: {max(frame_counts)} frames")
        print(f"  Mean: {np.mean(frame_counts):.1f} frames")
        print(f"  Median: {np.median(frame_counts):.1f} frames")

    # Cross-check with original data
    print(f"\n--- Cross-Check with Original PKL Files ---")

    import pickle

    with open('./data/openface.pkl', 'rb') as f:
        openface_data = pickle.load(f)

    with open('./data/label_fixed.pkl', 'rb') as f:
        label_data = pickle.load(f)

    print(f"\nChecking if expert/novice lengths match in original data...")

    original_mismatches = []

    for idx, sample_name in enumerate(sample_list):
        exp_of, nov_of = openface_data[idx]
        exp_label, nov_label = label_data[idx]

        # Original data is at full frame rate (25fps)
        exp_of_len = len(exp_of['face'])
        nov_of_len = len(nov_of['face'])

        exp_label_len = len(exp_label)
        nov_label_len = len(nov_label)

        # Check if expert and novice OpenFace have same length
        if exp_of_len != nov_of_len:
            original_mismatches.append({
                'sample': sample_name,
                'exp_of_len': exp_of_len,
                'nov_of_len': nov_of_len,
                'diff': abs(exp_of_len - nov_of_len)
            })

    if original_mismatches:
        print(f"\n⚠️  Found {len(original_mismatches)} samples with mismatched lengths in ORIGINAL OpenFace data!")
        print(f"\nThis is EXPECTED - expert and novice cameras can have slightly different frame counts.")
        print(f"\nTop 10 mismatches in original data:")
        print(f"{'Sample':<35} {'Expert':>10} {'Novice':>10} {'Diff':>8}")
        print("-" * 70)

        for m in sorted(original_mismatches, key=lambda x: x['diff'], reverse=True)[:10]:
            print(f"{m['sample']:<35} {m['exp_of_len']:>10} {m['nov_of_len']:>10} {m['diff']:>8}")

        print(f"\nDifference statistics (original data):")
        orig_diffs = [m['diff'] for m in original_mismatches]
        print(f"  Min: {min(orig_diffs)} frames")
        print(f"  Max: {max(orig_diffs)} frames")
        print(f"  Mean: {np.mean(orig_diffs):.1f} frames")
        print(f"  Median: {np.median(orig_diffs):.1f} frames")

    else:
        print(f"✅ All expert/novice pairs have identical lengths in original data")

    # Final analysis
    print(f"\n{'='*80}")
    print("ANALYSIS")
    print("="*80)

    if len(mismatches) > 0 and len(original_mismatches) > 0:
        print("\n⚠️  ISSUE DETECTED:")
        print("   The HDF5 dataset preserved the original frame count mismatches.")
        print("   This is actually CORRECT behavior since:")
        print("   1. Expert and novice are from different cameras")
        print("   2. Cameras can have slightly different frame counts")
        print("   3. Our processing correctly handles each camera independently")
        print("\n   However, for training you have two options:")
        print("   A. Keep as-is: Use expert and novice independently (treat as separate samples)")
        print("   B. Force alignment: Truncate to minimum length between expert/novice")
        print(f"\n   Current state: Expert and novice have independent lengths")

    elif len(mismatches) == 0:
        print("\n✅ PERFECT SYNCHRONIZATION!")
        print("   All expert/novice pairs have identical frame counts.")
        print("   This suggests:")
        print("   1. Original data was perfectly synchronized, OR")
        print("   2. Processing enforced alignment (truncated to minimum)")

    return {
        'total_samples': len(sample_list),
        'matched': len(matched),
        'mismatched': len(mismatches),
        'original_mismatches': len(original_mismatches)
    }

if __name__ == '__main__':
    results = verify_expert_novice_sync()

    print(f"\n{'='*80}")
    print("SUMMARY")
    print("="*80)
    print(f"HDF5 Dataset:")
    print(f"  Total samples: {results['total_samples']}")
    print(f"  Expert/Novice matched: {results['matched']}")
    print(f"  Expert/Novice mismatched: {results['mismatched']}")
    print(f"\nOriginal PKL Data:")
    print(f"  Expert/Novice mismatched: {results['original_mismatches']}")
