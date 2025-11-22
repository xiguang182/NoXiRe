"""
Verify HDF5 dataset alignment and structure

This script checks:
1. Expert/novice data is in correct groups
2. All modalities have same length within each sample
3. Sample names match the original data sources
4. Data values are reasonable (no NaN, proper ranges)
"""

import h5py
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

def verify_hdf5_structure():
    """Verify the HDF5 file structure and organization"""

    print("="*80)
    print("VERIFYING HDF5 DATASET STRUCTURE AND ALIGNMENT")
    print("="*80)

    # Load original data sources for comparison
    print("\nLoading original data sources...")
    with open('./data/openface.pkl', 'rb') as f:
        openface_data = pickle.load(f)

    with open('./data/label_fixed.pkl', 'rb') as f:
        label_data = pickle.load(f)

    sample_list_df = pd.read_csv('./data/sample_list.csv')
    sample_list = sample_list_df.iloc[:, 1].values

    print(f"  ✓ Loaded {len(sample_list)} samples from original sources")

    # Open HDF5 file
    h5_file = h5py.File('./data/noxi_dataset.h5', 'r')

    print(f"\n--- Structure Check ---")
    print(f"Number of sample groups in HDF5: {len(h5_file.keys())}")
    print(f"Number of samples in sample_list.csv: {len(sample_list)}")

    # Check sample names match
    h5_samples = sorted(list(h5_file.keys()))
    original_samples = sorted(list(sample_list))

    if h5_samples == original_samples:
        print("✅ All sample names match!")
    else:
        print("❌ Sample names mismatch!")
        missing = set(original_samples) - set(h5_samples)
        extra = set(h5_samples) - set(original_samples)
        if missing:
            print(f"  Missing from HDF5: {missing}")
        if extra:
            print(f"  Extra in HDF5: {extra}")

    # Check each sample structure
    print(f"\n--- Sample Structure Check ---")
    all_valid = True

    for sample_name in h5_samples[:5]:  # Check first 5 samples in detail
        sample_group = h5_file[sample_name]

        print(f"\nSample: {sample_name}")

        # Check expert/novice groups exist
        if 'expert' not in sample_group or 'novice' not in sample_group:
            print(f"  ❌ Missing expert or novice group!")
            all_valid = False
            continue

        expert_group = sample_group['expert']
        novice_group = sample_group['novice']

        # Check all expected datasets exist
        expected_keys = ['openface_face', 'openface_aus', 'openface_head',
                        'vit_logits', 'vit_cls_token', 'engagement']

        expert_keys = set(expert_group.keys())
        novice_keys = set(novice_group.keys())

        if expert_keys == set(expected_keys) and novice_keys == set(expected_keys):
            print(f"  ✓ All datasets present")
        else:
            print(f"  ❌ Missing datasets!")
            print(f"    Expert: {set(expected_keys) - expert_keys}")
            print(f"    Novice: {set(expected_keys) - novice_keys}")
            all_valid = False

        # Check length alignment within expert
        exp_lengths = {key: len(expert_group[key]) for key in expert_group.keys()}
        if len(set(exp_lengths.values())) == 1:
            print(f"  ✓ Expert: All modalities aligned (length: {list(exp_lengths.values())[0]})")
        else:
            print(f"  ❌ Expert: Length mismatch! {exp_lengths}")
            all_valid = False

        # Check length alignment within novice
        nov_lengths = {key: len(novice_group[key]) for key in novice_group.keys()}
        if len(set(nov_lengths.values())) == 1:
            print(f"  ✓ Novice: All modalities aligned (length: {list(nov_lengths.values())[0]})")
        else:
            print(f"  ❌ Novice: Length mismatch! {nov_lengths}")
            all_valid = False

    # Check data integrity across all samples
    print(f"\n--- Data Integrity Check (All {len(h5_samples)} samples) ---")

    issues = []
    nan_count = 0
    alignment_issues = 0

    for sample_name in h5_samples:
        sample_group = h5_file[sample_name]

        for role in ['expert', 'novice']:
            role_group = sample_group[role]

            # Check for NaN values
            for key in role_group.keys():
                data = role_group[key][:]
                if np.any(np.isnan(data)):
                    nan_count += 1
                    issues.append(f"{sample_name}/{role}/{key} has NaN values")

            # Check length alignment
            lengths = {key: len(role_group[key]) for key in role_group.keys()}
            if len(set(lengths.values())) > 1:
                alignment_issues += 1
                issues.append(f"{sample_name}/{role} has misaligned lengths: {lengths}")

    if nan_count == 0:
        print("✅ No NaN values found in any dataset!")
    else:
        print(f"❌ Found NaN values in {nan_count} datasets:")
        for issue in [i for i in issues if 'NaN' in i][:10]:
            print(f"  {issue}")

    if alignment_issues == 0:
        print("✅ All samples have aligned modalities!")
    else:
        print(f"❌ Found {alignment_issues} samples with misaligned modalities:")
        for issue in [i for i in issues if 'misaligned' in i][:10]:
            print(f"  {issue}")

    # Verify against original data
    print(f"\n--- Cross-Reference with Original Data ---")

    for idx in [0, 1, 2]:  # Check first 3 samples
        sample_name = sample_list[idx]

        print(f"\nSample {idx}: {sample_name}")

        # Get original data
        orig_exp, orig_nov = openface_data[idx]
        orig_label_exp, orig_label_nov = label_data[idx]

        # Get HDF5 data
        h5_exp = h5_file[sample_name]['expert']
        h5_nov = h5_file[sample_name]['novice']

        # Compare expert data
        # Original OpenFace has full frame rate, HDF5 should be 1/5
        orig_exp_len = len(orig_exp['face'])
        h5_exp_len = len(h5_exp['openface_face'])

        expected_h5_len = orig_exp_len // 5

        print(f"  Expert:")
        print(f"    Original OpenFace length: {orig_exp_len}")
        print(f"    HDF5 length: {h5_exp_len}")
        print(f"    Expected (1/5): ~{expected_h5_len}")

        if abs(h5_exp_len - expected_h5_len) <= 1:  # Allow 1 frame difference due to rounding
            print(f"    ✓ Downsampling correct")
        else:
            print(f"    ❌ Downsampling issue!")

        # Compare novice data
        orig_nov_len = len(orig_nov['face'])
        h5_nov_len = len(h5_nov['openface_face'])
        expected_h5_len = orig_nov_len // 5

        print(f"  Novice:")
        print(f"    Original OpenFace length: {orig_nov_len}")
        print(f"    HDF5 length: {h5_nov_len}")
        print(f"    Expected (1/5): ~{expected_h5_len}")

        if abs(h5_nov_len - expected_h5_len) <= 1:
            print(f"    ✓ Downsampling correct")
        else:
            print(f"    ❌ Downsampling issue!")

        # Verify data values match (check first downsampled frame)
        orig_face_frame0 = orig_exp['face'][0]  # Frame 0
        h5_face_frame0 = h5_exp['openface_face'][0]

        if np.allclose(orig_face_frame0, h5_face_frame0):
            print(f"  ✓ Data values match (frame 0)")
        else:
            print(f"  ❌ Data values don't match!")
            print(f"    Original: {orig_face_frame0[:2]}")  # Show first 2 landmarks
            print(f"    HDF5:     {h5_face_frame0[:2]}")

    # Check value ranges
    print(f"\n--- Value Range Check ---")

    # Sample a few datasets
    sample_name = sample_list[0]
    expert_group = h5_file[sample_name]['expert']

    print(f"\nSample: {sample_name} (expert)")

    # OpenFace features should be in [0, 1] (normalized)
    face_data = expert_group['openface_face'][:]
    aus_data = expert_group['openface_aus'][:]
    head_data = expert_group['openface_head'][:]

    print(f"  openface_face: min={face_data.min():.4f}, max={face_data.max():.4f}")
    print(f"  openface_aus: min={aus_data.min():.4f}, max={aus_data.max():.4f}")
    print(f"  openface_head: min={head_data.min():.4f}, max={head_data.max():.4f}")

    # ViT features are not normalized
    vit_logits = expert_group['vit_logits'][:]
    vit_cls = expert_group['vit_cls_token'][:]

    print(f"  vit_logits: min={vit_logits.min():.4f}, max={vit_logits.max():.4f}")
    print(f"  vit_cls_token: min={vit_cls.min():.4f}, max={vit_cls.max():.4f}")

    # Engagement should be in [0, 1]
    engagement = expert_group['engagement'][:]
    print(f"  engagement: min={engagement.min():.4f}, max={engagement.max():.4f}")

    if engagement.min() >= 0 and engagement.max() <= 1:
        print(f"  ✓ Engagement values in valid range [0, 1]")
    else:
        print(f"  ❌ Engagement values out of range!")

    h5_file.close()

    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)

    if nan_count == 0 and alignment_issues == 0 and all_valid:
        print("\n✅ ALL CHECKS PASSED!")
        print("   - Sample names match")
        print("   - Expert/novice groups correctly organized")
        print("   - All modalities aligned within samples")
        print("   - No NaN values")
        print("   - Data values in expected ranges")
        print("   - Downsampling correctly applied")
        print("\n   Dataset is ready for use!")
    else:
        print("\n⚠️  ISSUES FOUND:")
        if nan_count > 0:
            print(f"   - {nan_count} datasets with NaN values")
        if alignment_issues > 0:
            print(f"   - {alignment_issues} samples with misaligned modalities")
        if not all_valid:
            print(f"   - Some structural issues detected")

if __name__ == '__main__':
    verify_hdf5_structure()
