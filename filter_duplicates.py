import os
import shutil

def process_category(src_category_path, dest_category_path):
    if not os.path.exists(dest_category_path):
        os.makedirs(dest_category_path, exist_ok=True)
    
    # Iterate through items in the category folder
    # In grouped_dataset, these should be folders named by UUID, or individual files if they didn't match the pattern
    items = os.listdir(src_category_path)
    
    count = 0
    for item in items:
        item_path = os.path.join(src_category_path, item)
        
        if os.path.isdir(item_path):
            # It's a UUID group folder. Pick the first image.
            images = [f for f in os.listdir(item_path) if os.path.isfile(os.path.join(item_path, f))]
            if images:
                # specific logic: Pick the first one. 
                # Sorting ensures deterministic behavior if run multiple times
                images.sort() 
                first_image = images[0]
                
                src_image_path = os.path.join(item_path, first_image)
                dest_image_path = os.path.join(dest_category_path, first_image)
                
                shutil.copy2(src_image_path, dest_image_path)
                count += 1
        else:
            # It's a file directly in the category folder (no UUID group). 
            # Copy it directly as it is considered unique or ungrouped.
            shutil.copy2(item_path, os.path.join(dest_category_path, item))
            count += 1
            
    return count

def filter_dataset(src_root, dest_root):
    if not os.path.exists(src_root):
        print(f"Source directory not found: {src_root}")
        return

    print(f"Filtering dataset from {src_root} to {dest_root}")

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
                count = process_category(
                    os.path.join(split_src, category),
                    os.path.join(split_dest, category)
                )
                print(f"  [{idx+1}/{total_cats}] Processed category: {category} ({count} images preserved)")
    else:
        # Assume flat list of categories
        categories = [d for d in items if os.path.isdir(os.path.join(src_root, d))]
        for category in categories:
            count = process_category(
                os.path.join(src_root, category),
                os.path.join(dest_root, category)
            )
            print(f"Processed category: {category} ({count} images preserved)")

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    source_dir = os.path.join(script_dir, "grouped_dataset")
    target_dir = os.path.join(script_dir, "filtered_dataset")
    
    filter_dataset(source_dir, target_dir)