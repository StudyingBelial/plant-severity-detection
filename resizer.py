import os
import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def get_image_paths(folder_path):
    return [os.path.join(folder_path, f) for f in os.listdir(folder_path) 
            if os.path.isfile(os.path.join(folder_path, f))]

def resize_and_save_images(image_paths, src_root, dst_root, size=(224, 224), jpeg_quality=95):
    for src_path in image_paths:
        img = cv2.imread(src_path)
        if img is None:
            continue

        resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        
        # Calculate relative path from the RAW_DATA_PATH to maintain folder structure
        rel_path = os.path.relpath(src_path, src_root)
        dst_path = os.path.join(dst_root, rel_path)

        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        cv2.imwrite(dst_path, resized, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

def _process_batch(batch, src_root, dst_root):
    resize_and_save_images(
        image_paths=batch,
        src_root=src_root,
        dst_root=dst_root
    )

if __name__ == "__main__":
    RAW_DATA_PATH = "raw_dataset"
    TARGET_ROOT = "resized_dataset"
    SUBSETS = ["train", "valid"]
    
    # 1. Identify all plants that have a 'blight' version across BOTH subsets first
    all_subset_folders = []
    for s in SUBSETS:
        p = os.path.join(RAW_DATA_PATH, s)
        if os.path.exists(p):
            all_subset_folders.extend(os.listdir(p))
    
    # Get unique plant names that have 'blight' folders anywhere in the dataset
    blighted_plants = list(set([f.split("_", 1)[0] for f in all_subset_folders if "blight" in f.lower()]))
    print(f"Detected plants with blight: {blighted_plants}")

    all_full_paths = []

    # 2. Collect images from each subset based on the master plant list
    for subset in SUBSETS:
        subset_path = os.path.join(RAW_DATA_PATH, subset)
        if not os.path.exists(subset_path):
            print(f"Warning: {subset_path} not found.")
            continue
            
        folders_in_subset = os.listdir(subset_path)
        
        # Filter: Must be in our master plant list, must be 'blight' or 'healthy', exclude 'corn'
        filtered_folders = [
            f for f in folders_in_subset 
            if any(plant in f for plant in blighted_plants) 
            and ("blight" in f.lower() or "healthy" in f.lower())
            and "corn" not in f.lower()
        ]
        
        subset_image_count = 0
        for folder in filtered_folders:
            folder_full_path = os.path.join(subset_path, folder)
            images = get_image_paths(folder_full_path)
            all_full_paths.extend(images)
            subset_image_count += len(images)
        
        print(f"Found {subset_image_count} images in '{subset}'")

    if not all_full_paths:
        print("No images found. Check your folder names and RAW_DATA_PATH.")
        exit()

    # 3. Process with ThreadPool
    print(f"Total images to process: {len(all_full_paths)}")
    chunked_full_paths = [list(chunk) for chunk in np.array_split(all_full_paths, 100) if len(chunk) > 0]

    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(_process_batch, batch, RAW_DATA_PATH, TARGET_ROOT) for batch in chunked_full_paths]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Resizing Progress"):
            future.result() 

    print("Processing complete.")