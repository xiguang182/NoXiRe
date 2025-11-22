import numpy as np
from pathlib import Path
import pandas as pd

def analyze_nan_pattern():
    """Analyze where NaN values are located in ViT features"""

    print("="*80)
    print("ANALYZING NaN PATTERNS IN ViT NPZ FILES")
    print("="*80)

    # Load sample list
    sample_list_df = pd.read_csv('./data/sample_list.csv')
    sample_list = sample_list_df.iloc[:, 1].values

    nan_summary = []

    for sample in sample_list:
        for role in ['expert', 'novice']:
            npz_path = Path(f'./data/aria-noxi/{sample}/{role}.video[crop].v5_pure.npz')

            if not npz_path.exists():
                continue

            data = np.load(npz_path)
            logits = data['logits']
            cls_token = data['cls_token']

            total_frames = len(logits)

            # Check which rows have NaN in logits
            logits_nan_mask = np.any(np.isnan(logits), axis=1)  # (T,) boolean array
            cls_nan_mask = np.any(np.isnan(cls_token), axis=1)  # (T,) boolean array

            # Combine masks (if either has NaN)
            combined_nan_mask = logits_nan_mask | cls_nan_mask

            nan_count = combined_nan_mask.sum()

            if nan_count > 0:
                # Find indices of NaN rows
                nan_indices = np.where(combined_nan_mask)[0]

                # Analyze pattern
                first_nan = nan_indices[0]
                last_nan = nan_indices[-1]

                # Check if NaNs are contiguous
                if len(nan_indices) == last_nan - first_nan + 1:
                    pattern = "contiguous"
                else:
                    pattern = "scattered"

                # Check if at edges
                at_start = (first_nan == 0)
                at_end = (last_nan == total_frames - 1)

                if at_start and at_end:
                    location = "both_edges"
                elif at_start:
                    location = "start_only"
                elif at_end:
                    location = "end_only"
                else:
                    location = "middle"

                nan_summary.append({
                    'sample': sample,
                    'role': role,
                    'total_frames': total_frames,
                    'nan_count': nan_count,
                    'nan_percentage': 100 * nan_count / total_frames,
                    'first_nan_idx': first_nan,
                    'last_nan_idx': last_nan,
                    'pattern': pattern,
                    'location': location,
                    'first_valid_idx': last_nan + 1 if at_start else 0,
                    'last_valid_idx': first_nan - 1 if at_end and not at_start else total_frames - 1
                })

    # Convert to DataFrame for analysis
    df = pd.DataFrame(nan_summary)

    print(f"\nTotal samples with NaN: {len(df)}")
    print(f"\nPattern distribution:")
    print(df['pattern'].value_counts())
    print(f"\nLocation distribution:")
    print(df['location'].value_counts())

    print(f"\n--- Detailed Analysis ---")
    print(f"\nNaN percentage statistics:")
    print(f"  Mean: {df['nan_percentage'].mean():.2f}%")
    print(f"  Median: {df['nan_percentage'].median():.2f}%")
    print(f"  Min: {df['nan_percentage'].min():.2f}%")
    print(f"  Max: {df['nan_percentage'].max():.2f}%")

    # Show samples with highest NaN percentage
    print(f"\nTop 10 samples with highest NaN percentage:")
    top_nan = df.nlargest(10, 'nan_percentage')[['sample', 'role', 'total_frames',
                                                    'nan_count', 'nan_percentage',
                                                    'location', 'pattern']]
    print(top_nan.to_string(index=False))

    # Check if we can simply trim edges
    edge_only = df[df['location'].isin(['start_only', 'end_only', 'both_edges'])]
    middle_nans = df[df['location'] == 'middle']

    print(f"\n--- Trimming Feasibility ---")
    print(f"Samples with NaN only at edges: {len(edge_only)}/{len(df)}")
    print(f"Samples with NaN in middle: {len(middle_nans)}/{len(df)}")

    if len(middle_nans) > 0:
        print(f"\nSamples with NaN in middle (problematic for trimming):")
        print(middle_nans[['sample', 'role', 'first_nan_idx', 'last_nan_idx',
                           'total_frames']].to_string(index=False))

    # Show a few examples in detail
    print(f"\n--- Example Samples (First 5) ---")
    for idx, row in df.head(5).iterrows():
        print(f"\n{row['sample']} ({row['role']}):")
        print(f"  Total frames: {row['total_frames']}")
        print(f"  NaN frames: {row['nan_count']} ({row['nan_percentage']:.2f}%)")
        print(f"  NaN range: [{row['first_nan_idx']}, {row['last_nan_idx']}]")
        print(f"  Location: {row['location']}, Pattern: {row['pattern']}")

        if row['location'] in ['start_only', 'both_edges']:
            print(f"  First valid frame: {row['first_valid_idx']}")
        if row['location'] in ['end_only', 'both_edges']:
            print(f"  Last valid frame: {row['last_valid_idx']}")

        # Load and show actual values
        npz_path = Path(f"./data/aria-noxi/{row['sample']}/{row['role']}.video[crop].v5_pure.npz")
        data = np.load(npz_path)
        logits = data['logits']

        # Show first few and last few rows
        print(f"  First 3 frames NaN status: {[np.any(np.isnan(logits[i])) for i in range(min(3, len(logits)))]}")
        print(f"  Last 3 frames NaN status: {[np.any(np.isnan(logits[i])) for i in range(max(0, len(logits)-3), len(logits))]}")

    # Save summary to CSV for further inspection
    df.to_csv('./data/vit_nan_analysis.csv', index=False)
    print(f"\n--- Summary saved to data/vit_nan_analysis.csv ---")

    return df

if __name__ == '__main__':
    df = analyze_nan_pattern()

    print("\n" + "="*80)
    print("RECOMMENDATION")
    print("="*80)

    edge_only = df[df['location'].isin(['start_only', 'end_only', 'both_edges'])]
    middle_nans = df[df['location'] == 'middle']

    if len(middle_nans) == 0:
        print("\n✅ All NaN values are at edges! Safe to trim.")
        print(f"\nStrategy:")
        print(f"  - For each sample, identify valid frame range [first_valid, last_valid]")
        print(f"  - Trim all modalities (OpenFace, ViT, labels) to this range")
        print(f"  - This will also solve the alignment issues!")

        avg_loss = df['nan_percentage'].mean()
        print(f"\nExpected data loss: {avg_loss:.2f}% on average")
    else:
        print(f"\n⚠️  {len(middle_nans)} samples have NaN in the middle.")
        print(f"Options:")
        print(f"  1. Interpolate NaN values in the middle")
        print(f"  2. Exclude these {len(middle_nans)} samples from training")
        print(f"  3. Re-extract ViT features for these samples only")
