import pickle
import numpy as np

def verify_fixed_labels():
    """Quick verification of the fixed labels"""

    print("="*80)
    print("VERIFYING FIXED LABELS")
    print("="*80)

    # Load both versions
    with open('./data/label.pkl', 'rb') as f:
        original = pickle.load(f)

    with open('./data/label_fixed.pkl', 'rb') as f:
        fixed = pickle.load(f)

    print(f"\nSamples in original: {len(original)}")
    print(f"Samples in fixed: {len(fixed)}")

    # Check for NaN
    original_nan_count = 0
    fixed_nan_count = 0

    for idx in range(len(original)):
        exp_orig, nov_orig = original[idx]
        exp_fixed, nov_fixed = fixed[idx]

        if np.any(np.isnan(exp_orig)) or np.any(np.isnan(nov_orig)):
            original_nan_count += 1

        if np.any(np.isnan(exp_fixed)) or np.any(np.isnan(nov_fixed)):
            fixed_nan_count += 1

    print(f"\nSamples with NaN:")
    print(f"  Original: {original_nan_count}/81")
    print(f"  Fixed: {fixed_nan_count}/81")

    # Check value ranges
    print(f"\n--- Value Range Check ---")
    all_values = []
    for exp, nov in fixed:
        all_values.extend(exp)
        all_values.extend(nov)

    all_values = np.array(all_values)

    print(f"Min value: {all_values.min():.6f}")
    print(f"Max value: {all_values.max():.6f}")
    print(f"Mean value: {all_values.mean():.6f}")
    print(f"Std value: {all_values.std():.6f}")

    # Check if any values are out of expected range [0, 1]
    out_of_range = np.sum((all_values < 0) | (all_values > 1))
    print(f"\nValues out of [0, 1] range: {out_of_range}")

    if fixed_nan_count == 0 and out_of_range == 0:
        print("\n✅ Verification PASSED!")
        print("   - No NaN values remain")
        print("   - All values in valid range [0, 1]")
        print("   - Ready for use in HDF5 creation")
    else:
        print("\n⚠️ Verification ISSUES:")
        if fixed_nan_count > 0:
            print(f"   - Still have {fixed_nan_count} samples with NaN")
        if out_of_range > 0:
            print(f"   - Have {out_of_range} values outside [0, 1] range")

if __name__ == '__main__':
    verify_fixed_labels()
