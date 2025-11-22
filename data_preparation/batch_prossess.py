import torch
import os
import cv2
from retinaface import RetinaFace
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import numpy as np
import argparse # Re-introduced for index control
from tqdm import tqdm
from pathlib import Path
import gc 
import re # For sorting folders numerically

# --- GLOBAL CONFIGURATION (Simplified) ---
FRAME_STRIDE = 5
LOGITS_DIM = 7
CLS_DIM = 768   
OUTPUT_SUFFIX = '.v5_pure.npz'
MODEL_NAME = "mo-thecreator/vit-Facial-Expression-Recognition"
# ----------------------------------------

def setup_models():
    """Loads models and sets up CUDA/MPS device."""
    if torch.cuda.is_available():
        print("CUDA device found.")
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        print("MPS device found.")
        device = torch.device("mps")
    else:
        print("Warning: No GPU found. Using CPU.")
        device = torch.device("cpu")
        
    print(f"--- Using device: {device} ---")

    print("Loading RetinaFace (called directly)...")
    
    print(f"Loading ER-Backbone ({MODEL_NAME})...")
    
    try:
        er_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
        # output_hidden_states=True is necessary to get the CLS token
        er_model = AutoModelForImageClassification.from_pretrained(MODEL_NAME, output_hidden_states=True).to(device)
        er_model.eval()
        print("...ER-Backbone loaded successfully.")
    except Exception as e:
        print(f"--- [!] Fatal Error: Could not load ER-Backbone. ---")
        print(f"Error details: {e}")
        exit() 
    
    return er_processor, er_model, device

def get_pure_face_vector(img_pil, processor, model, device):
    """
    Runs the full v5.1 pipeline (Detect -> Crop -> Extract Dual Feature).
    Returns a dictionary: {'logits': 7D, 'cls_token': 768D}.
    (Function body remains identical)
    """
    # --- 1. Detection (RetinaFace) ---
    try:
        faces = RetinaFace.detect_faces(np.array(img_pil))
        if not isinstance(faces, dict) or len(faces) == 0:
            return None, "FACE_NOT_FOUND"
        
        face_id = sorted(
            faces.keys(), 
            key=lambda k: (faces[k]['facial_area'][2] - faces[k]['facial_area'][0]) * (faces[k]['facial_area'][3] - faces[k]['facial_area'][1]), 
            reverse=True
        )[0]
        box = faces[face_id]['facial_area']

    except Exception as e:
        return None, f"DETECTION_ERROR: {e}"

    # --- 2. Cropping ---
    padding = 20
    # Note: cv2 reads as numpy BGR. PIL requires RGB.
    face_crop_pil = Image.fromarray(cv2.cvtColor(np.array(img_pil), cv2.COLOR_BGR2RGB)).crop((
        max(0, box[0] - padding), max(0, box[1] - padding),
        min(img_pil.width, box[2] + padding), min(img_pil.height, box[3] + padding)
    ))

    # --- 3. Extraction (Dual Feature) ---
    with torch.no_grad():
        try:
            inputs = processor(face_crop_pil, return_tensors="pt").to(device)
            outputs = model(**inputs)
            
            v_7d = outputs.logits.squeeze().cpu().numpy()
            v_768d = outputs.hidden_states[-1][:, 0, :].squeeze().cpu().numpy()
            
            return {'logits': v_7d, 'cls_token': v_768d}, "SUCCESS"
        except Exception as e:
            return None, f"EXTRACTION_ERROR: {e}"


def process_videos_in_folder(folder_path, processor, model, device):
    """Processes all videos within a single specified folder."""
    
    folder_name = folder_path.name
    all_videos = list(folder_path.glob('*.mp4'))
    processed_count = 0

    for video_path in tqdm(all_videos, desc=f"Folder {folder_name}", leave=False, unit="video"):
        output_path = video_path.with_suffix(OUTPUT_SUFFIX)

        if output_path.exists():
            continue

        print(f"\n[Processing] {video_path.name}...")
        
        all_logits_list = []
        all_cls_list = []
        
        # ... (Video processing loop is the same) ...
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened(): continue
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            for i in tqdm(range(total_frames), desc=f"  -> {video_path.name}", leave=False, unit="frame"):
                ret, frame = cap.read()
                
                if i % FRAME_STRIDE != 0:
                    all_logits_list.append(np.full(LOGITS_DIM, np.nan)) 
                    all_cls_list.append(np.full(CLS_DIM, np.nan)) 
                    continue
                
                if not ret: break
                
                # Note: We create PIL Image from the numpy frame here
                feature_dict, status = get_pure_face_vector(Image.fromarray(frame), processor, model, device)
                
                if feature_dict is not None:
                    all_logits_list.append(feature_dict['logits'])
                    all_cls_list.append(feature_dict['cls_token'])
                else:
                    all_logits_list.append(np.full(LOGITS_DIM, np.nan))
                    all_cls_list.append(np.full(CLS_DIM, np.nan))
            
            cap.release()
            
            # 6. Saving the Dual Features to .NPZ
            final_logits_array = np.array(all_logits_list)
            final_cls_array = np.array(all_cls_list)
            
            # Final check to ensure feature array length matches total frames
            if final_logits_array.shape[0] != total_frames:
                 print(f"\n[!] WARNING: Array length mismatch! Expected {total_frames}, got {final_logits_array.shape[0]}. Saving anyway.")

            np.savez_compressed(
                output_path, 
                logits=final_logits_array, 
                cls_token=final_cls_array
            )
            
            print(f"\n  -> [✓] Success! {video_path.name} features saved.")
            processed_count = 1
        
        except Exception as e:
            print(f"\n  -> [!] FATAL ERROR: Processing {video_path.name} failed with unhandled exception: {e}")
            processed_count = 0
            if 'cap' in locals() and cap.isOpened(): cap.release()

    return processed_count


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="v5.22 Batch Feature Extractor (Indexed Split)")
    # --- MODIFIED: default=1, required=False ---
    parser.add_argument('--start_index', type=int, default=41, help="Starting index of the folders to process (e.g., 1 for 001_...)")
    # --- MODIFIED: default=84, required=False ---
    parser.add_argument('--end_index', type=int, default=69, help="Ending index of the folders to process (e.g., 84 for 084_...)")
    parser.add_argument('--data_root', type=str, default='data/aria-noxi', 
                        help="Path to the main data folder (e.g., ../data/aria-noxi)")
    
    args = parser.parse_args()

    print(f"--- Starting v5.22 Batch Processing (Indexed Split) ---")
    print(f"[Data Root]: {args.data_root}")
    print(f"[Processing Range]: {args.start_index} to {args.end_index}")

    # 1. Load models (once)
    processor, model, device = setup_models()
    
    # 2. Get all folders and sort them numerically
    base_data_path = Path(args.data_root)
    if not base_data_path.is_dir():
        print(f"[!] Fatal Error: Data directory not found: {base_data_path}")
        exit()

    # Use glob to find all subdirectories and sort them by the leading number
    all_folders = [p for p in base_data_path.iterdir() if p.is_dir() and re.match(r'^\d{3}_', p.name)]
    
    # Custom sort based on the leading number (e.g., 001, 002, ...)
    all_folders.sort(key=lambda p: int(p.name[:3]))
    
    # --- Dynamic adjustment of end_index if default=84 is too high ---
    if args.end_index > len(all_folders):
        print(f"Warning: end_index ({args.end_index}) is greater than total folders ({len(all_folders)}). Setting end_index to {len(all_folders)}.")
        args.end_index = len(all_folders)
    # --- End adjustment ---

    # 3. Filter the list based on the provided index range
    
    # Map index (1 to 84) to array index (0 to 83)
    start_idx = args.start_index - 1
    end_idx = args.end_index
    
    if start_idx < 0 or start_idx >= end_idx:
        print(f"[!] Error: Invalid index range specified.")
        print(f"    Available range is 1 to {len(all_folders)}.")
        exit()

    folders_to_process = all_folders[start_idx:end_idx]
    print(f"--- Found {len(all_folders)} total folders. Processing {len(folders_to_process)} folders. ---")
    # print(all_folders)

    # 4. Main processing loop
    total_processed_count = 0
    for folder_path in tqdm(folders_to_process, desc="[Overall Progress]", unit="folder"):
        count = process_videos_in_folder(folder_path, processor, model, device)
        total_processed_count += count

    print(f"\n--- [✓] Batch Processing Complete. Total videos processed: {total_processed_count}. ---")