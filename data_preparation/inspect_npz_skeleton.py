import numpy as np
from pathlib import Path
import pandas as pd

def inspect_npz_files():
    """Inspect npz files in aria-noxi folders"""

    print("="*80)
    print("INSPECTING NPZ FILES")
    print("="*80)

    # Load sample list
    sample_list_df = pd.read_csv('./data/sample_list.csv')
    sample_list = sample_list_df.iloc[:, 1].values

    print(f"\nTotal samples in sample_list.csv: {len(sample_list)}")

    # Check npz files
    npz_found = 0
    npz_missing = []
    npz_data_info = []

    for sample in sample_list:
        exp_path = Path(f'./data/aria-noxi/{sample}/expert.video[crop].v5_pure.npz')
        nov_path = Path(f'./data/aria-noxi/{sample}/novice.video[crop].v5_pure.npz')

        if exp_path.exists() and nov_path.exists():
            npz_found += 1

            # Load and inspect
            exp_data = np.load(exp_path)
            nov_data = np.load(nov_path)

            exp_keys = list(exp_data.keys())
            nov_keys = list(nov_data.keys())

            npz_data_info.append({
                'sample': sample,
                'exp_keys': exp_keys,
                'nov_keys': nov_keys,
                'exp_shape': {k: exp_data[k].shape for k in exp_keys},
                'nov_shape': {k: nov_data[k].shape for k in nov_keys},
            })
        else:
            npz_missing.append(sample)

    print(f"\nNPZ files found: {npz_found}/{len(sample_list)}")

    if npz_missing:
        print(f"\nMissing NPZ files for samples:")
        for sample in npz_missing[:10]:
            print(f"  {sample}")
        if len(npz_missing) > 10:
            print(f"  ... and {len(npz_missing)-10} more")

    # Show first sample structure
    if npz_data_info:
        print(f"\nFirst sample structure:")
        first = npz_data_info[0]
        print(f"  Sample: {first['sample']}")
        print(f"  Expert keys: {first['exp_keys']}")
        print(f"  Expert shapes: {first['exp_shape']}")
        print(f"  Novice keys: {first['nov_keys']}")
        print(f"  Novice shapes: {first['nov_shape']}")

        # Check for NaN in npz files
        print(f"\n--- NaN Analysis for NPZ files ---")
        nan_count = 0
        for info in npz_data_info:
            sample = info['sample']
            exp_path = Path(f'./data/aria-noxi/{sample}/expert.video[crop].v5_pure.npz')
            nov_path = Path(f'./data/aria-noxi/{sample}/novice.video[crop].v5_pure.npz')

            exp_data = np.load(exp_path)
            nov_data = np.load(nov_path)

            for key in exp_data.keys():
                if np.isnan(exp_data[key]).any():
                    print(f"  {sample} expert[{key}]: contains NaN")
                    nan_count += 1

            for key in nov_data.keys():
                if np.isnan(nov_data[key]).any():
                    print(f"  {sample} novice[{key}]: contains NaN")
                    nan_count += 1

        if nan_count == 0:
            print("  No NaN values found in NPZ files!")

    print("\n" + "="*80)
    print("INSPECTING SKELETON NPY FILES")
    print("="*80)

    skeleton_dir = Path('./data/processed_data/skeleton')

    if not skeleton_dir.exists():
        print(f"\nSkeleton directory does not exist: {skeleton_dir}")
        return

    skeleton_files = list(skeleton_dir.glob('*_skel.npy'))
    print(f"\nTotal skeleton files found: {len(skeleton_files)}")

    # Expected: 2 files per sample (expert and novice)
    expected_files = len(sample_list) * 2

    print(f"Expected skeleton files: {expected_files}")

    if skeleton_files:
        # Check first file
        first_file = skeleton_files[0]
        data = np.load(first_file)

        print(f"\nFirst file: {first_file.name}")
        print(f"  Shape: {data.shape}")
        print(f"  Dtype: {data.dtype}")

        # Check for NaN
        print(f"\n--- NaN Analysis for Skeleton files ---")
        nan_count = 0
        for skel_file in skeleton_files[:20]:  # Check first 20
            data = np.load(skel_file)
            if np.isnan(data).any():
                nan_pct = 100 * np.isnan(data).sum() / data.size
                print(f"  {skel_file.name}: {np.isnan(data).sum()} NaNs ({nan_pct:.2f}%)")
                nan_count += 1

        if nan_count == 0:
            print("  No NaN values found in first 20 skeleton files!")

        # Check naming pattern
        print(f"\n--- Naming Pattern Check ---")
        # Expected pattern: XXX_YYYY-MM-DD_City_role_skel.npy
        print(f"Sample filenames:")
        for f in skeleton_files[:5]:
            print(f"  {f.name}")

if __name__ == '__main__':
    inspect_npz_files()
