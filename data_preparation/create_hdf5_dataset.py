"""
Unified HDF5 Dataset Creation Script

This script creates a single HDF5 file containing all aligned multimodal data:
- OpenFace features (face landmarks, action units, head pose)
- ViT features (cls_token, logits)
- Engagement labels

All data is downsampled to 1/5 frame rate to align with ViT feature extraction.
"""

import h5py
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

def load_data_sources():
    """Load all data sources"""
    print("Loading data sources...")

    # Load OpenFace features
    with open('./data/openface.pkl', 'rb') as f:
        openface_data = pickle.load(f)
    print(f"  ✓ OpenFace: {len(openface_data)} samples")

    # Load fixed labels
    with open('./data/label_fixed.pkl', 'rb') as f:
        label_data = pickle.load(f)
    print(f"  ✓ Labels: {len(label_data)} samples")

    # Load sample list
    sample_list_df = pd.read_csv('./data/sample_list.csv')
    sample_list = sample_list_df.iloc[:, 1].values
    print(f"  ✓ Sample list: {len(sample_list)} samples")

    return openface_data, label_data, sample_list

def downsample_array(arr, factor=5, start_idx=0):
    """
    Downsample array by taking every Nth element starting from start_idx

    Args:
        arr: Input array
        factor: Downsampling factor (default 5)
        start_idx: Starting index (default 0)

    Returns:
        Downsampled array
    """
    return arr[start_idx::factor]

def process_sample(sample_name, openface_exp, openface_nov,
                   label_exp, label_nov, vit_exp_data, vit_nov_data,
                   trim_start_sec=10, trim_end_sec=30, original_fps=25):
    """
    Process a single sample: downsample and align all modalities

    Args:
        trim_start_sec: Remove first N seconds (greeting phase)
        trim_end_sec: Remove last N seconds (farewell phase)
        original_fps: Original frame rate (default 25fps for NoXi)

    Returns:
        Dictionary with processed data for expert and novice
    """
    # Calculate trim frames at original frame rate
    trim_start_frames = int(trim_start_sec * original_fps)
    trim_end_frames = int(trim_end_sec * original_fps)

    # STEP 1: Find minimum length BEFORE downsampling to handle misaligned data
    exp_original_lens = [len(openface_exp['face']), len(label_exp), len(vit_exp_data['logits'])]
    nov_original_lens = [len(openface_nov['face']), len(label_nov), len(vit_nov_data['logits'])]

    exp_min_original = min(exp_original_lens)
    nov_min_original = min(nov_original_lens)

    # Apply trimming: remove first trim_start_frames and last trim_end_frames
    # Make sure we have enough frames to trim
    if exp_min_original > trim_start_frames + trim_end_frames:
        exp_min_original = exp_min_original - trim_end_frames
        exp_start_idx = trim_start_frames
    else:
        # Video too short, don't trim
        exp_start_idx = 0

    if nov_min_original > trim_start_frames + trim_end_frames:
        nov_min_original = nov_min_original - trim_end_frames
        nov_start_idx = trim_start_frames
    else:
        # Video too short, don't trim
        nov_start_idx = 0

    # Truncate all original data with trimming (remove greeting/farewell)
    # Trim format: [start_idx : end_idx] where end_idx = min_original (already reduced by trim_end_frames)
    exp_face_trunc = openface_exp['face'][exp_start_idx:exp_min_original]
    exp_aus_trunc = openface_exp['aus'][exp_start_idx:exp_min_original]
    exp_head_trunc = openface_exp['head'][exp_start_idx:exp_min_original]
    exp_label_trunc = label_exp[exp_start_idx:exp_min_original]
    exp_vit_logits_trunc = vit_exp_data['logits'][exp_start_idx:exp_min_original]
    exp_vit_cls_trunc = vit_exp_data['cls_token'][exp_start_idx:exp_min_original]

    nov_face_trunc = openface_nov['face'][nov_start_idx:nov_min_original]
    nov_aus_trunc = openface_nov['aus'][nov_start_idx:nov_min_original]
    nov_head_trunc = openface_nov['head'][nov_start_idx:nov_min_original]
    nov_label_trunc = label_nov[nov_start_idx:nov_min_original]
    nov_vit_logits_trunc = vit_nov_data['logits'][nov_start_idx:nov_min_original]
    nov_vit_cls_trunc = vit_nov_data['cls_token'][nov_start_idx:nov_min_original]

    # STEP 2: Downsample to every 5th frame
    exp_face_down = downsample_array(exp_face_trunc, factor=5, start_idx=0)
    exp_aus_down = downsample_array(exp_aus_trunc, factor=5, start_idx=0)
    exp_head_down = downsample_array(exp_head_trunc, factor=5, start_idx=0)
    exp_label_down = downsample_array(exp_label_trunc, factor=5, start_idx=0)

    nov_face_down = downsample_array(nov_face_trunc, factor=5, start_idx=0)
    nov_aus_down = downsample_array(nov_aus_trunc, factor=5, start_idx=0)
    nov_head_down = downsample_array(nov_head_trunc, factor=5, start_idx=0)
    nov_label_down = downsample_array(nov_label_trunc, factor=5, start_idx=0)

    # Downsample ViT and get only non-NaN frames
    exp_vit_logits_down = downsample_array(exp_vit_logits_trunc, factor=5, start_idx=0)
    exp_vit_cls_down = downsample_array(exp_vit_cls_trunc, factor=5, start_idx=0)

    nov_vit_logits_down = downsample_array(nov_vit_logits_trunc, factor=5, start_idx=0)
    nov_vit_cls_down = downsample_array(nov_vit_cls_trunc, factor=5, start_idx=0)

    # STEP 3: Filter out NaN frames in ViT (and corresponding frames in other modalities)
    # IMPORTANT: Expert and novice are from same session (2 cameras), so they must have
    # the SAME frames. We use a combined mask to ensure synchronization.

    exp_valid_mask = ~np.any(np.isnan(exp_vit_logits_down), axis=1)
    nov_valid_mask = ~np.any(np.isnan(nov_vit_logits_down), axis=1)

    # Ensure both masks are same length (truncate to minimum)
    min_mask_len = min(len(exp_valid_mask), len(nov_valid_mask))
    exp_valid_mask = exp_valid_mask[:min_mask_len]
    nov_valid_mask = nov_valid_mask[:min_mask_len]

    # Combine masks: keep frame only if BOTH expert AND novice are valid
    # This ensures expert and novice have EXACTLY the same frames
    combined_valid_mask = exp_valid_mask & nov_valid_mask

    # Truncate all data to mask length
    exp_face_down = exp_face_down[:min_mask_len]
    exp_aus_down = exp_aus_down[:min_mask_len]
    exp_head_down = exp_head_down[:min_mask_len]
    exp_label_down = exp_label_down[:min_mask_len]
    exp_vit_logits_down = exp_vit_logits_down[:min_mask_len]
    exp_vit_cls_down = exp_vit_cls_down[:min_mask_len]

    nov_face_down = nov_face_down[:min_mask_len]
    nov_aus_down = nov_aus_down[:min_mask_len]
    nov_head_down = nov_head_down[:min_mask_len]
    nov_label_down = nov_label_down[:min_mask_len]
    nov_vit_logits_down = nov_vit_logits_down[:min_mask_len]
    nov_vit_cls_down = nov_vit_cls_down[:min_mask_len]

    # Apply combined mask to all modalities (same mask for both expert and novice)
    expert_data = {
        'openface_face': exp_face_down[combined_valid_mask],
        'openface_aus': exp_aus_down[combined_valid_mask],
        'openface_head': exp_head_down[combined_valid_mask],
        'vit_logits': exp_vit_logits_down[combined_valid_mask],
        'vit_cls_token': exp_vit_cls_down[combined_valid_mask],
        'engagement': exp_label_down[combined_valid_mask]
    }

    novice_data = {
        'openface_face': nov_face_down[combined_valid_mask],
        'openface_aus': nov_aus_down[combined_valid_mask],
        'openface_head': nov_head_down[combined_valid_mask],
        'vit_logits': nov_vit_logits_down[combined_valid_mask],
        'vit_cls_token': nov_vit_cls_down[combined_valid_mask],
        'engagement': nov_label_down[combined_valid_mask]
    }

    # Expert and novice now have EXACTLY the same number of frames
    exp_len = len(expert_data['openface_face'])
    nov_len = len(novice_data['openface_face'])

    # Sanity check
    assert exp_len == nov_len, f"Expert/Novice length mismatch: {exp_len} != {nov_len}"

    return expert_data, novice_data, exp_len, nov_len

def create_hdf5_dataset(output_path='./data/noxi_dataset.h5'):
    """
    Create unified HDF5 dataset with all modalities
    """
    print("="*80)
    print("CREATING UNIFIED HDF5 DATASET")
    print("="*80)

    # Load all data sources
    openface_data, label_data, sample_list = load_data_sources()

    # Create HDF5 file
    print(f"\nCreating HDF5 file: {output_path}")
    h5_file = h5py.File(output_path, 'w')

    # Track statistics
    total_expert_frames = 0
    total_novice_frames = 0
    length_stats = []

    # Process each sample
    print("\nProcessing samples...")
    for idx, sample_name in enumerate(tqdm(sample_list, desc='Creating HDF5')):
        # Get OpenFace data
        openface_exp, openface_nov = openface_data[idx]

        # Get labels
        label_exp, label_nov = label_data[idx]

        # Load ViT data
        vit_exp_path = Path(f'./data/aria-noxi/{sample_name}/expert.video[crop].v5_pure.npz')
        vit_nov_path = Path(f'./data/aria-noxi/{sample_name}/novice.video[crop].v5_pure.npz')

        vit_exp_data = np.load(vit_exp_path)
        vit_nov_data = np.load(vit_nov_path)

        # Process and align
        expert_data, novice_data, exp_len, nov_len = process_sample(
            sample_name, openface_exp, openface_nov,
            label_exp, label_nov, vit_exp_data, vit_nov_data
        )

        # Create group for this sample
        sample_group = h5_file.create_group(sample_name)

        # Save expert data
        expert_group = sample_group.create_group('expert')
        for key, value in expert_data.items():
            expert_group.create_dataset(key, data=value, compression='gzip', compression_opts=4)

        # Save novice data
        novice_group = sample_group.create_group('novice')
        for key, value in novice_data.items():
            novice_group.create_dataset(key, data=value, compression='gzip', compression_opts=4)

        # Update statistics
        total_expert_frames += exp_len
        total_novice_frames += nov_len
        length_stats.append({
            'sample': sample_name,
            'expert_frames': exp_len,
            'novice_frames': nov_len
        })

    # Save metadata
    h5_file.attrs['num_samples'] = len(sample_list)
    h5_file.attrs['total_expert_frames'] = total_expert_frames
    h5_file.attrs['total_novice_frames'] = total_novice_frames
    h5_file.attrs['frame_rate'] = '5fps (downsampled from 25fps)'
    h5_file.attrs['trimming'] = 'First 10s and last 30s removed (greeting/farewell phases)'
    h5_file.attrs['modalities'] = 'openface_face, openface_aus, openface_head, vit_logits, vit_cls_token, engagement'
    h5_file.attrs['description'] = 'NoXi Rapport Recognition Dataset - Multimodal features downsampled to 1/5 frame rate with trimming'

    # Close file
    h5_file.close()

    print(f"\n✅ HDF5 file created successfully!")

    # Print statistics
    print("\n" + "="*80)
    print("DATASET STATISTICS")
    print("="*80)
    print(f"\nTotal samples: {len(sample_list)}")
    print(f"Total expert frames: {total_expert_frames:,}")
    print(f"Total novice frames: {total_novice_frames:,}")
    print(f"Total frames: {total_expert_frames + total_novice_frames:,}")

    # Length statistics
    exp_lengths = [s['expert_frames'] for s in length_stats]
    nov_lengths = [s['novice_frames'] for s in length_stats]

    print(f"\nFrame length statistics (after downsampling to 1/5):")
    print(f"  Expert - Min: {min(exp_lengths)}, Max: {max(exp_lengths)}, Mean: {np.mean(exp_lengths):.1f}")
    print(f"  Novice - Min: {min(nov_lengths)}, Max: {max(nov_lengths)}, Mean: {np.mean(nov_lengths):.1f}")

    # Show data structure
    print(f"\n--- Data Structure ---")
    print(f"HDF5 structure:")
    print(f"  sample_name/")
    print(f"    expert/")
    print(f"      openface_face (T, 68, 2) - face landmarks")
    print(f"      openface_aus (T, 17) - action units")
    print(f"      openface_head (T, 6) - head pose")
    print(f"      vit_logits (T, 7) - ViT emotion logits")
    print(f"      vit_cls_token (T, 768) - ViT CLS token")
    print(f"      engagement (T,) - engagement labels")
    print(f"    novice/")
    print(f"      [same structure]")

    # File size
    file_size = Path(output_path).stat().st_size / (1024**3)  # GB
    print(f"\nFile size: {file_size:.2f} GB")

    return length_stats

def inspect_hdf5(hdf5_path='./data/noxi_dataset.h5'):
    """Quick inspection of created HDF5 file"""
    print("\n" + "="*80)
    print("INSPECTING HDF5 FILE")
    print("="*80)

    with h5py.File(hdf5_path, 'r') as f:
        print(f"\nAttributes:")
        for key, value in f.attrs.items():
            print(f"  {key}: {value}")

        print(f"\nSample groups: {len(f.keys())}")

        # Inspect first sample
        first_sample = list(f.keys())[0]
        print(f"\nFirst sample: {first_sample}")

        exp_group = f[first_sample]['expert']
        print(f"\n  Expert datasets:")
        for key in exp_group.keys():
            shape = exp_group[key].shape
            dtype = exp_group[key].dtype
            print(f"    {key}: {shape}, {dtype}")

if __name__ == '__main__':
    # Create the dataset
    stats = create_hdf5_dataset(output_path='./data/noxi_dataset.h5')

    # Inspect the created file
    inspect_hdf5('./data/noxi_dataset.h5')

    print("\n" + "="*80)
    print("DONE!")
    print("="*80)
    print("\nNext steps:")
    print("  1. Test loading data from HDF5 with a PyTorch DataLoader")
    print("  2. Create Lightning DataModule using this HDF5 file")
    print("  3. Start training!")
