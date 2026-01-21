import kagglehub
import os
import shutil

# Download latest version
path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")

print("Path to dataset files:", path)

# Define the target path in the current directory
target_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'new-plant-diseases-dataset')

# Remove the target directory if it already exists to avoid conflicts
if os.path.exists(target_path):
    shutil.rmtree(target_path)

# Copy the dataset from the cache to the target path
shutil.copytree(path, target_path)

print(f"Dataset downloaded and extracted to: {target_path}")