import torch
from scipy import ndimage
from torchvision import transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
import os
from PIL import Image
import torch
from transformers import Sam2Processor, Sam2Model
import cv2
from torch.utils.data import Dataset
from concurrent.futures import ThreadPoolExecutor

def leaf_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    return batch

def save_image_async(path, img_np):
    cv2.imwrite(path, cv2.cvtColor(img_np.astype(np.uint8), cv2.COLOR_RGB2BGR))
    
class LeafDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        try:
            image = Image.open(path).convert("RGB")
            return {"image": image, "path": path}
        except Exception as e:
            return None
        
def refine_mask_geometric(mask):
    """
    Ensures the leaf is a solid silhouette and the concrete is ignored.
    """
    mask = mask.astype(np.uint8)
    h, w = mask.shape
    
    # 1. Check if the edges are 'active'. 
    # If the concrete floor was selected, the mask will touch the image borders.
    edge_pixels = np.concatenate([mask[0,:], mask[-1,:], mask[:,0], mask[:,-1]])
    if np.mean(edge_pixels) > 0.4: # If >40% of edges are '1', it's likely background
        mask = 1 - mask

    # 2. Fill Holes (Healing the leaf)
    # Concrete shadows can look like holes; this fills them.
    mask = ndimage.binary_fill_holes(mask).astype(np.uint8)

    # 3. Morphological Cleaning
    # Removes small noise/specks from the concrete texture
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. Connected Components
    # Keeps ONLY the largest object in the image (the leaf).
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = (labels == largest_label).astype(np.uint8)

    return mask

def isolate_leaves_fast(all_image_paths, src_root, output_root, model, processor, device, batch_size=8):
    save_executor = ThreadPoolExecutor(max_workers=4)
    dataset = LeafDataset(all_image_paths)
    dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=0, collate_fn=leaf_collate_fn)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Processing"):
            images = [item["image"] for item in batch]
            paths = [item["path"] for item in batch]

            input_boxes = []
            input_points = []
            input_labels = []

            for img in images:
                w, h = img.size
                
                # BOX: [xmin, ymin, xmax, ymax] 
                # Defined slightly inside the image to avoid concrete at the very edges
                box_coords = [w*0.05, h*0.05, w*0.95, h*0.95]
                
                # POINTS: Center(1), 4 Corners(0)
                pts = [[w//2, h//2], [15, 15], [w-15, 15], [15, h-15], [w-15, h-15]]
                lbls = [1, 0, 0, 0, 0] 

                # --- FIXING THE NESTING ERROR ---
                input_boxes.append([box_coords]) # Must be 3 levels: [batch][object][coords]
                input_points.append([pts])       # Must be 4 levels: [batch][object][point][coords]
                input_labels.append([lbls])

            inputs = processor(
                images=images, 
                input_boxes=input_boxes,
                input_points=input_points, 
                input_labels=input_labels, 
                return_tensors="pt"
            ).to(device)

            outputs = model(**inputs)
            masks = processor.post_process_masks(
                outputs.pred_masks.cpu(), 
                inputs["original_sizes"].cpu()
            )

            for i, path in enumerate(paths):
                # We select the highest-scoring mask
                best_idx = torch.argmax(outputs.iou_scores[i, 0]).item()
                raw_mask = masks[i][0, best_idx].numpy().astype(np.uint8)
                
                # Apply the geometric refinement logic
                final_mask = refine_mask_geometric(raw_mask)
                
                img_np = np.array(images[i])
                isolated_img = img_np * final_mask[:, :, None]
                
                # Save
                rel_path = os.path.relpath(path, src_root)
                save_path = os.path.join(output_root, rel_path)
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                save_executor.submit(save_image_async, save_path, isolated_img)

    save_executor.shutdown(wait=True)
    
get_image_paths = lambda folder_path: [file for file in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, file))]

if __name__ == "__main__":
    # 1. Setup Model and Processor from Hugging Face
    tiny = "facebook/sam2.1-hiera-tiny"  # Or "sam2.1-hiera-base-plus" for higher accuracy
    plus = "facebook/sam2.1-hiera-base-plus"
    large = "facebook/sam2.1-hiera-large"
    model_id = large
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    PROCESSOR = Sam2Processor.from_pretrained(model_id)
    MODEL = Sam2Model.from_pretrained(model_id).to(device)

    if device == "cuda":
        print("Cuda Detected!")
    else:
        print("Cuda Not Found!")
    
    RAW_DATA_PATH = "filtered_dataset"
    subsets = ["train", "valid"]
    all_full_paths = []

    for subset in subsets:
        subset_path = os.path.join(RAW_DATA_PATH, subset)
        if not os.path.exists(subset_path):
            continue
            
        all_folders = os.listdir(subset_path)
        blighted_plants = list(set([folder.split("_", 1)[0] for folder in all_folders if "blight" in folder.lower()]))
        blighted_to_read = [folder for folder in all_folders if any(plant in folder for plant in blighted_plants)]
        filtered_to_read = [folder for folder in blighted_to_read if "blight" in folder.lower() or "healthy" in folder.lower()]
        
        to_read_dir_paths = [os.path.join(subset_path, folder) for folder in filtered_to_read]
        
        for folder_path in to_read_dir_paths:
            images = get_image_paths(folder_path)
            for filename in images:
                all_full_paths.append(os.path.join(folder_path, filename))

    print("Mapped! Now Processing!")
        
    isolate_leaves_fast(all_full_paths, src_root=RAW_DATA_PATH, output_root="isolated_dataset", model = MODEL, processor = PROCESSOR, device = device, batch_size=8)
    
    print("Filtering done successfully")