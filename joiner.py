import os
import shutil

def reorganize_dataset():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to the deep nested folder containing train and valid
    # Based on workspace structure: new-plant-diseases-dataset/New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)/
    source_nested_dir = os.path.join(
        current_dir, 
        "new-plant-diseases-dataset", 
        "New Plant Diseases Dataset(Augmented)", 
        "New Plant Diseases Dataset(Augmented)"
    )
    
    # Destination folder
    raw_dataset_dir = os.path.join(current_dir, "raw_dataset")
    
    # The top level folder to delete after moving
    folder_to_delete = os.path.join(current_dir, "new-plant-diseases-dataset")

    # Create raw_dataset directory
    if not os.path.exists(raw_dataset_dir):
        print(f"Creating directory: {raw_dataset_dir}")
        os.makedirs(raw_dataset_dir)

    # Move train folder
    source_train = os.path.join(source_nested_dir, "train")
    dest_train = os.path.join(raw_dataset_dir, "train")
    
    if os.path.exists(source_train):
        print(f"Moving {source_train} to {dest_train}")
        shutil.move(source_train, dest_train)
    else:
        print(f"Source train folder not found at: {source_train}")

    # Move valid folder
    source_valid = os.path.join(source_nested_dir, "valid")
    dest_valid = os.path.join(raw_dataset_dir, "valid")
    
    if os.path.exists(source_valid):
        print(f"Moving {source_valid} to {dest_valid}")
        shutil.move(source_valid, dest_valid)
    else:
        print(f"Source valid folder not found at: {source_valid}")

    # Delete the original folder
    if os.path.exists(folder_to_delete):
        print(f"Deleting original folder: {folder_to_delete}")
        shutil.rmtree(folder_to_delete)
    else:
        print(f"Original folder to delete not found: {folder_to_delete}")

if __name__ == "__main__":
    reorganize_dataset()