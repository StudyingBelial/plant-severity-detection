"""
Docstring for resizer

Running this file resizes all the images in RAW_DATA var and stores them in TARGET_ROOT var
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import os
import cv2
import numpy as np

get_image_paths = lambda folder_path: [file for file in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, file))]

def resize_and_save_images(
    image_paths,
    src_root,
    dst_root,
    size=(224, 224),
    jpeg_quality=95
):
    for src_path in image_paths:
        # Read image
        img = cv2.imread(src_path)
        if img is None:
            continue

        # Resize (best for downscaling)
        resized = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

        # Preserve relative directory structure
        rel_path = os.path.relpath(src_path, src_root)
        dst_path = os.path.join(dst_root, rel_path)

        # Ensure output directory exists
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)

        # Save JPEG
        cv2.imwrite(
            dst_path,
            resized,
            [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        )

def _process_batch(batch, root_path = "resized"):
    resize_and_save_images(
        image_paths=batch,
        src_root=RAW_DATA_PATH,
        dst_root=root_path
    )

if __name__ == "__main__":
    RAW_DATA_PATH = "raw_dataset"
    TARGET_ROOT = "resized_dataset"
    
    subsets = ["train", "valid"]
    all_full_paths = []

    for subset in subsets:
        subset_path = os.path.join(RAW_DATA_PATH, subset)
        if not os.path.exists(subset_path):
            print(f"Warning: {subset_path} does not exist. Skipping.")
            continue
            
        all_folders = os.listdir(subset_path)
        
        # Filter logic to identify plants with blight and keep only blight/healthy versions
        blighted_plants = list(set([folder.split("_", 1)[0] for folder in all_folders if "blight" in folder.lower()]))
        blighted_to_read = [folder for folder in all_folders if any(plant in folder for plant in blighted_plants)]
        filtered_to_read = [folder for folder in blighted_to_read if ("blight" in folder.lower() or "healthy" in folder.lower()) and not "corn" in folder.lower()]
        
        # Construct paths for this subset
        to_read_dir_paths = [os.path.join(subset_path, folder) for folder in filtered_to_read]

        folder_to_images = {}
        for item in to_read_dir_paths:
            folder_to_images[item] = get_image_paths(item)
            
        for folder_path, filenames in folder_to_images.items():
            for filename in filenames:
                full_path = os.path.join(folder_path, filename)
                all_full_paths.append(full_path)

    if not all_full_paths:
        print("No images found to process.")
        exit()

    chunked_full_paths = [list(chunk) for chunk in np.array_split(all_full_paths, 100) if len(chunk) > 0]

    futures = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        for batch in chunked_full_paths:
            futures.append(executor.submit(_process_batch, batch, TARGET_ROOT))
        for future in tqdm(as_completed(futures), total=len(futures), desc="Chunks completed"):
            future.result()  # Propagate exceptions if any