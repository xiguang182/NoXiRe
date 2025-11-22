import numpy as np
from pathlib import Path

def detailed_inspection():
    """Detailed inspection of NaN pattern in a single sample"""

    print("="*80)
    print("DETAILED NaN INSPECTION - SINGLE SAMPLE")
    print("="*80)

    # Pick first sample
    sample = '001_2016-03-17_Paris'
    role = 'expert'

    npz_path = Path(f'./data/aria-noxi/{sample}/{role}.video[crop].v5_pure.npz')
    data = np.load(npz_path)

    logits = data['logits']
    cls_token = data['cls_token']

    print(f"\nSample: {sample} ({role})")
    print(f"Shape - logits: {logits.shape}, cls_token: {cls_token.shape}")

    # Check NaN pattern row by row
    logits_nan_mask = np.any(np.isnan(logits), axis=1)
    cls_nan_mask = np.any(np.isnan(cls_token), axis=1)

    total_frames = len(logits)
    nan_frames = logits_nan_mask.sum()

    print(f"\nTotal frames: {total_frames}")
    print(f"Frames with NaN in logits: {nan_frames} ({100*nan_frames/total_frames:.2f}%)")

    # Find the pattern
    print(f"\n--- First 20 frames ---")
    for i in range(min(20, total_frames)):
        logits_has_nan = np.any(np.isnan(logits[i]))
        cls_has_nan = np.any(np.isnan(cls_token[i]))
        print(f"Frame {i:3d}: logits={'NaN' if logits_has_nan else 'OK '}, "
              f"cls={'NaN' if cls_has_nan else 'OK '}")

    print(f"\n--- Last 20 frames ---")
    for i in range(max(0, total_frames-20), total_frames):
        logits_has_nan = np.any(np.isnan(logits[i]))
        cls_has_nan = np.any(np.isnan(cls_token[i]))
        print(f"Frame {i:5d}: logits={'NaN' if logits_has_nan else 'OK '}, "
              f"cls={'NaN' if cls_has_nan else 'OK '}")

    # Check if there's a pattern (every Nth frame is NaN)
    valid_indices = np.where(~logits_nan_mask)[0]
    nan_indices = np.where(logits_nan_mask)[0]

    print(f"\n--- Pattern Analysis ---")
    print(f"Valid frames: {len(valid_indices)}")
    print(f"NaN frames: {len(nan_indices)}")

    if len(valid_indices) > 10:
        # Check spacing between valid frames
        valid_diffs = np.diff(valid_indices)
        unique_diffs = np.unique(valid_diffs)

        print(f"\nSpacing between valid frames:")
        print(f"  Unique spacings: {unique_diffs[:10]}")

        if len(unique_diffs) == 1:
            print(f"  Pattern: Every {unique_diffs[0]}th frame is valid (regular sampling)")
        elif len(unique_diffs) <= 3:
            print(f"  Pattern: Mostly regular with spacing {unique_diffs}")
        else:
            print(f"  Pattern: Irregular spacing")

        # Check if it's a simple downsampling pattern
        if len(valid_indices) * 5 == total_frames:
            print(f"\n  ⭐ DETECTED: This looks like 5x downsampling!")
            print(f"     Total frames: {total_frames}")
            print(f"     Valid frames: {len(valid_indices)}")
            print(f"     Ratio: 1:5")
            print(f"     Interpretation: ViT features extracted at 1/5 of OpenFace rate")

    print(f"\n--- First 10 valid frame indices ---")
    print(valid_indices[:10])

    print(f"\n--- First 10 NaN frame indices ---")
    print(nan_indices[:10])

    # Check actual values
    print(f"\n--- Sample Values ---")
    print(f"First valid frame (idx {valid_indices[0]}):")
    print(f"  logits: {logits[valid_indices[0]]}")
    print(f"  cls_token (first 5): {cls_token[valid_indices[0]][:5]}")

    if len(valid_indices) > 1:
        print(f"\nSecond valid frame (idx {valid_indices[1]}):")
        print(f"  logits: {logits[valid_indices[1]]}")
        print(f"  cls_token (first 5): {cls_token[valid_indices[1]][:5]}")

    print(f"\nFirst NaN frame (idx {nan_indices[0]}):")
    print(f"  logits: {logits[nan_indices[0]]}")
    print(f"  cls_token (first 5): {cls_token[nan_indices[0]][:5]}")

    return {
        'total_frames': total_frames,
        'valid_frames': len(valid_indices),
        'valid_indices': valid_indices,
        'ratio': len(valid_indices) / total_frames
    }

if __name__ == '__main__':
    result = detailed_inspection()

    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    print(f"\nValid frames ratio: {result['ratio']:.4f} (approximately 1:{1/result['ratio']:.1f})")

    if abs(result['ratio'] - 0.2) < 0.01:  # Within 1% of 0.2 (1/5)
        print("\n✅ This is NOT corruption - it's a sparse sampling pattern!")
        print("   ViT features were extracted at 1/5 the frame rate of OpenFace.")
        print("\nOptions:")
        print("  1. Upsample ViT features (repeat each feature 5 times)")
        print("  2. Downsample OpenFace features (take every 5th frame)")
        print("  3. Use interpolation to fill NaN values in ViT features")
        print("\nRecommendation: Use option 3 (interpolation) or option 1 (repeat)")
        print("  - Interpolation: More sophisticated, smooth transitions")
        print("  - Repeat: Simpler, assumes features don't change much between frames")
