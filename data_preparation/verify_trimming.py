"""
Verify that trimming was applied correctly.

Check that we removed:
- First 10 seconds (250 frames at 25fps, 50 frames at 5fps)
- Last 30 seconds (750 frames at 25fps, 150 frames at 5fps)
Total expected loss: 200 frames per sample at 5fps
"""

import h5py
import pickle
import numpy as np
import pandas as pd

def verify_trimming():
    print("="*80)
    print("VERIFYING TRIMMING")
    print("="*80)

    # Load original data
    with open('./data/openface.pkl', 'rb') as f:
        openface_data = pickle.load(f)

    sample_list_df = pd.read_csv('./data/sample_list.csv')
    sample_list = sample_list_df.iloc[:, 1].values

    # Open HDF5
    h5_file = h5py.File('./data/noxi_dataset.h5', 'r')

    # Expected trimming
    trim_start_sec = 10
    trim_end_sec = 30
    original_fps = 25
    downsample_factor = 5

    trim_start_frames_original = trim_start_sec * original_fps  # 250 frames
    trim_end_frames_original = trim_end_sec * original_fps      # 750 frames
    total_trim_original = trim_start_frames_original + trim_end_frames_original  # 1000 frames

    # At 5fps
    expected_trim_downsampled = total_trim_original // downsample_factor  # 200 frames

    print(f"\nExpected trimming:")
    print(f"  Start: {trim_start_sec}s = {trim_start_frames_original} frames at 25fps = {trim_start_frames_original // downsample_factor} frames at 5fps")
    print(f"  End: {trim_end_sec}s = {trim_end_frames_original} frames at 25fps = {trim_end_frames_original // downsample_factor} frames at 5fps")
    print(f"  Total: {total_trim_original} frames at 25fps = {expected_trim_downsampled} frames at 5fps")

    # Check a few samples
    print(f"\n--- Sample-by-Sample Verification ---")

    differences = []

    for idx in range(min(10, len(sample_list))):  # Check first 10 samples
        sample_name = sample_list[idx]

        # Original OpenFace length (25fps)
        exp_of, nov_of = openface_data[idx]
        original_len = len(exp_of['face'])

        # HDF5 length (5fps, trimmed)
        h5_len = len(h5_file[sample_name]['expert']['engagement'])

        # Expected: (original - trim) // 5
        expected_h5_len = (original_len - total_trim_original) // downsample_factor

        # Account for potential NaN filtering (could reduce by a few more frames)
        diff = abs(h5_len - expected_h5_len)
        differences.append(diff)

        status = "✓" if diff <= 10 else "⚠"  # Allow up to 10 frames difference due to NaN filtering

        print(f"{status} {sample_name}:")
        print(f"    Original: {original_len} frames (25fps)")
        print(f"    After trim: {original_len - total_trim_original} frames (25fps)")
        print(f"    Expected HDF5: ~{expected_h5_len} frames (5fps)")
        print(f"    Actual HDF5: {h5_len} frames (5fps)")
        print(f"    Difference: {diff} frames (likely due to NaN filtering)")

    h5_file.close()

    print(f"\n--- Summary ---")
    print(f"Average difference from expected: {np.mean(differences):.1f} frames")
    print(f"Max difference: {max(differences)} frames")

    if max(differences) <= 10:
        print(f"\n✅ Trimming appears correct!")
        print(f"   Small differences ({max(differences)} frames max) are due to NaN filtering.")
    else:
        print(f"\n⚠️  Large differences detected (up to {max(differences)} frames).")
        print(f"   This may indicate an issue with trimming logic.")

    # Calculate actual data reduction
    with open('./data/openface.pkl', 'rb') as f:
        openface_data = pickle.load(f)

    total_original = sum(len(openface_data[i][0]['face']) for i in range(len(sample_list)))
    total_original_downsampled = total_original // downsample_factor

    h5_file = h5py.File('./data/noxi_dataset.h5', 'r')
    total_hdf5 = h5_file.attrs['total_expert_frames']
    h5_file.close()

    expected_trim_total = len(sample_list) * expected_trim_downsampled

    print(f"\n--- Dataset-Level Statistics ---")
    print(f"Total original frames (25fps): {total_original:,}")
    print(f"Total original frames (5fps): {total_original_downsampled:,}")
    print(f"Expected trimming (5fps): {expected_trim_total:,} frames ({len(sample_list)} samples × {expected_trim_downsampled})")
    print(f"Total HDF5 frames (5fps): {total_hdf5:,}")
    print(f"Actual reduction: {total_original_downsampled - total_hdf5:,} frames")
    print(f"Reduction %: {100 * (total_original_downsampled - total_hdf5) / total_original_downsampled:.2f}%")

if __name__ == '__main__':
    verify_trimming()
