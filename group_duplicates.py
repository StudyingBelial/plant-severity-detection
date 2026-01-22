import os
import shutil
from collections import defaultdict

def group_images_in_category(src_category_path, dest_category_path):
    if not os.path.exists(dest_category_path):
        os.makedirs(dest_category_path, exist_ok=True)

    # Map UUID to list of files
    groups = defaultdict(list)
    files = [f for f in os.listdir(src_category_path) if os.path.isfile(os.path.join(src_category_path, f))]
    
    # If no files, return
    if not files:
        return

    for filename in files:
        # Check for the separator pattern
        if "___" in filename:
            uuid_part = filename.split("___")[0].strip()
            groups[uuid_part].append(filename)
        else:
            # Copy files that don't match the pattern directly
            shutil.copy2(os.path.join(src_category_path, filename), os.path.join(dest_category_path, filename))
    
    # Process each group
    for uuid, group_files in groups.items():
        # Create subfolder named after the UUID
        target_dir = os.path.join(dest_category_path, uuid)
        os.makedirs(target_dir, exist_ok=True)
        
        # Copy files
        for file_to_copy in group_files:
            src = os.path.join(src_category_path, file_to_copy)
            dst = os.path.join(target_dir, file_to_copy)
            shutil.copy2(src, dst)

def process_dataset(src_root, dest_root):
    if not os.path.exists(src_root):
        print(f"Source directory not found: {src_root}")
        return

    print(f"Processing dataset from {src_root} to {dest_root}")

    # Check if we have train/valid structure
    items = os.listdir(src_root)
    has_splits = "train" in items or "valid" in items
    
    if has_splits:
        splits = [d for d in items if os.path.isdir(os.path.join(src_root, d)) and d in ["train", "valid", "test"]]
        for split in splits:
            split_src = os.path.join(src_root, split)
            split_dest = os.path.join(dest_root, split)
            print(f"Processing split: {split}")
            
            if not os.path.exists(split_src):
                continue
                
            categories = [d for d in os.listdir(split_src) if os.path.isdir(os.path.join(split_src, d))]
            total_cats = len(categories)
            for idx, category in enumerate(categories):
                print(f"  [{idx+1}/{total_cats}] Processing category: {category}")
                group_images_in_category(
                    os.path.join(split_src, category),
                    os.path.join(split_dest, category)
                )
    else:
        # Assume flat list of categories
        categories = [d for d in items if os.path.isdir(os.path.join(src_root, d))]
        for category in categories:
            print(f"Processing category: {category}")
            group_images_in_category(
                os.path.join(src_root, category),
                os.path.join(dest_root, category)
            )

if __name__ == "__main__":
    # Updated paths relative to the script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    source_dir = os.path.join(script_dir, "resized_dataset")
    target_dir = os.path.join(script_dir, "grouped_dataset")
    
    process_dataset(source_dir, target_dir)
