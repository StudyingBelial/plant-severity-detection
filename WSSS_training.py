import torch
import logging
import sys
# Core library for creating and manipulating tensors, performing computations, and enabling GPU acceleration in deep learning workflows.

import torch.nn as nn
# Provides classes for building neural network layers and modules, such as Linear, Conv2d, and Sequential, to define model architectures.

import torch.optim as optim
# Contains optimizers like SGD, Adam, and RMSprop for updating model parameters during training via backpropagation.

#import torchmetrics
# Offers pre-built metric classes (e.g., Accuracy, Precision, F1Score) for evaluating model performance on tasks like classification or regression.

from torchvision import datasets, models
# Imports dataset loaders (e.g., MNIST, CIFAR10) and pre-trained models (e.g., ResNet, VGG) for computer vision tasks.

from torchvision import transforms as T
# Provides image transformation classes (e.g., ToTensor, Normalize, RandomCrop) for data preprocessing and augmentation.

from torch.utils.data import DataLoader, Dataset
# Class for creating iterable batches from datasets, handling shuffling, sampling, and parallel loading during training.

from tqdm import tqdm
# Function to wrap iterables (e.g., loops) with progress bars, displaying ETA, speed, and metrics for monitoring long-running processes like epochs.

import numpy as np
# Library for numerical operations on arrays, including array creation, manipulation, and conversions between NumPy arrays and PyTorch tensors.

import torchvision.transforms.functional as TF

import torch.nn.functional as F

import cv2

import os

from PIL import Image

import pandas as pd

import torchvision.transforms as transforms

from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt

from sklearn.metrics import precision_score, recall_score


BATCH_SIZE = 32
NUM_WORKERS = 0

RES_MEAN = (0.485, 0.456, 0.406)
RES_STD = (0.229, 0.224, 0.225)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_train = transforms.Compose([
    transforms.RandomResizedCrop(size=224, scale=(0.8, 1.0)), 
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(RES_MEAN, RES_STD),
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(RES_MEAN, RES_STD)
])

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        else:
            return focal_loss.sum()

def get_all_image_paths(folder_path):
    paths = []
    # Check items in the folder (e.g. 'train')
    if os.path.exists(folder_path):
        for category in os.listdir(folder_path):
            category_path = os.path.join(folder_path, category)
            
            # If it's a category folder, collect all images inside
            if os.path.isdir(category_path):
                for img_name in os.listdir(category_path):
                    img_path = os.path.join(category_path, img_name)
                    if os.path.isfile(img_path):
                        paths.append(img_path.replace("\\", "/"))
            
    return paths

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Use register_full_backward_hook for gradients
        self.hook_b = target_layer.register_full_backward_hook(self.save_gradients)
        self.hook_f = target_layer.register_forward_hook(self.save_activations)

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def save_activations(self, module, input, output):
        self.activations = output

    def close(self):
        self.hook_b.remove()
        self.hook_f.remove()

    def __call__(self, x, class_idx=None):
        self.model.eval()
        
        # Forward pass
        output = self.model(x)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        # Zero grads
        self.model.zero_grad()
        
        # Backward pass for specific class (score)
        score = output[:, class_idx]
        score.backward(retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients
        activations = self.activations.clone()
        
        # --- HiResCAM Implementation ---
        # 1. Element-wise weighting (Activations * Gradients)
        # This prevents the "spreading" of importance to the whole feature map 
        # that happens with Global Average Pooling in Grad-CAM.
        weighted_activations = gradients * activations
        
        # 2. Sum over the channels to get the heatmap
        heatmap = torch.sum(weighted_activations, dim=1).squeeze()
        
        # 3. Apply ReLU to focus on features that have a positive influence
        heatmap = torch.relu(heatmap)
        
        # Normalize
        heatmap = heatmap.cpu().detach().numpy()
        if np.max(heatmap) != 0:
            heatmap /= np.max(heatmap)
        
        return heatmap

def add_noise_to_background(image, noise_sigma=25):
    # Ensure input is numpy array
    if not isinstance(image, np.ndarray):
        img = np.array(image)
    else:
        img = image.copy()
        
    # 2. Create a mask of the background (where the image is black)
    # We use a small threshold in case of compression artifacts
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    background_mask = (gray <= 5).astype(np.uint8) # 1 for background, 0 for leaf
    
    # 3. Use a neutral grey for background as per recommendation
    # "neutral" agricultural color to avoid model confusion
    mean_color = (128, 128, 128) 
        
    # 4. Fill the background with the mean leaf color
    noised_bg = img.copy()
    noised_bg[background_mask == 1] = mean_color
    
    # Return as PIL Image for torchvision transforms compatibility
    return Image.fromarray(noised_bg.astype(np.uint8))

# Custom Dataset
class ImageDataset(Dataset):
    def __init__(self, csv_file, is_train=False, transform=None):
        self.df = pd.read_csv(csv_file)
        self.is_train = is_train
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        image_path = self.df.iloc[idx, 0]
        image = Image.open(image_path).convert("RGB")
        
        # 1. Create Eroded Mask 
        # (Must be done before background fill so we have the original leaf shape)
        img_np = np.array(image)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        # kernel = np.ones((15, 15), np.uint8) # 15px erosion as requested
        kernel = np.ones((4, 4), np.uint8) # Reduced to 3px to include halos
        mask_eroded = cv2.erode(mask, kernel, iterations=1)
        mask_pil = Image.fromarray(mask_eroded)
        
        # 2. Add Background Camouflage
        image = add_noise_to_background(image)
        
        # 3. Apply Synchronized Transforms
        if self.is_train:
            # Random Resized Crop - Softened from (0.4, 1.0) to (0.8, 1.0)
            i, j, h, w = transforms.RandomResizedCrop.get_params(
                image, scale=(0.8, 1.0), ratio=(3. / 4., 4. / 3.))
            image = TF.resized_crop(image, i, j, h, w, (224, 224))
            mask_pil = TF.resized_crop(mask_pil, i, j, h, w, (224, 224), interpolation=transforms.InterpolationMode.NEAREST)
            
            # Random Horizontal Flip
            if np.random.rand() > 0.5:
                image = TF.hflip(image)
                mask_pil = TF.hflip(mask_pil)
            
            # Additional VFlip to further reduce orientation bias
            if np.random.rand() > 0.5:
                image = TF.vflip(image)
                mask_pil = TF.vflip(mask_pil)
                
            # Heavy "Field Condition" Simulations - Softened Jitter
            image = transforms.ColorJitter(
                brightness=0.3, # Reduced from 0.5
                contrast=0.3,   # Reduced from 0.5
                saturation=0.3, # Reduced from 0.5
                hue=0.1         # Reduced from 0.2
            )(image)
            
            # GaussianBlur (Image only) - Kept strong to simulate out-of-focus
            image = transforms.GaussianBlur(kernel_size=(5, 9), sigma=(0.1, 5))(image)
        else:
            # Resize for validation
            image = TF.resize(image, (224, 224))
            mask_pil = TF.resize(mask_pil, (224, 224), interpolation=transforms.InterpolationMode.NEAREST)

        # 4. Finalize
        # ToTensor
        image = TF.to_tensor(image)
        mask_tensor = TF.to_tensor(mask_pil) # [1, 224, 224]
        
        # Normalize Image
        image = TF.normalize(image, RES_MEAN, RES_STD)
            
        labels = torch.tensor(self.df.iloc[idx, 1:2].values.astype("float32"))
        return {
            "image": image, 
            "mask": mask_tensor,
            "path":image_path, 
            "labels" : labels
            }

def apply_mask_hook(module, input, output):
    module.stored_activations = output
    if hasattr(module, 'current_mask') and module.current_mask is not None:
        mask = module.current_mask # [B, 1, 224, 224]
        # Resize mask to feature map size 
        mask_s = F.interpolate(mask, size=output.shape[2:], mode='nearest')
        return output * mask_s
    return output

def get_model():
    # Upgrade to ConvNeXt-Tiny
    try:
        model = models.convnext_tiny(weights="DEFAULT")
    except:
        logging.info("ConvNeXt not found in torchvision, falling back to ResNet18 but this is not recommended for severity.")
        model = models.resnet18(weights="DEFAULT")
    
    # Check if it is ConvNeXt or ResNet (fallback)
    if hasattr(model, 'classifier'):
        # ConvNeXt
        # (classifier): Sequential(
        #   (0): LayerNorm2d((768,), eps=1e-06, elementwise_affine=True)
        #   (1): Flatten(start_dim=1, end_dim=-1)
        #   (2): Linear(in_features=768, out_features=1000, bias=True)
        # )
        number_of_features = model.classifier[2].in_features
        model.classifier[2] = nn.Sequential(
            nn.Linear(number_of_features, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )
        # Hook on last feature stage (stage 7 typically)
        target_layer = model.features[-1]
    else:
        # ResNet
        number_of_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Linear(number_of_features, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1)
        )
        target_layer = model.layer4

    # Register the "Guided Attention" hook
    target_layer.register_forward_hook(apply_mask_hook)
    
    # Store reference to target layer for easy access in training/CAM
    model.grad_cam_layer = target_layer
    model.grad_cam_layer.current_mask = None
    
    return model.to(DEVICE)

def train_model(model, train_dataloader, val_dataloader, criterion, optimizer, epochs, scheduler=None):
    # Ensure directory exists
    os.makedirs("cam_models", exist_ok=True)

    logging.info(f"Training Started")
    # Dictionary to store history for all metrics
    history = {
        'train_loss': [], 'val_loss': [],
        'train_prec': [], 'val_prec': [],
        'train_rec': [], 'val_rec': []
    }
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        
        model.train()
        running_loss = 0.0
        
        # Lists to store predictions and labels for metric calculation
        train_preds, train_labels = [], []
        
        # logging.info("Running DataLoader") # Reduced logging verbosity
        for batch in train_dataloader:
            
            images = batch["image"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)
            masks = batch["mask"].to(DEVICE)
            
            # Apply Mask via Hook
            # Using generic attribute set in get_model()
            model.grad_cam_layer.current_mask = masks
            
            optimizer.zero_grad()

            # Apply CutMix with 50% probability
            outputs = model(images)
            loss = criterion(outputs, labels.float().view(-1, 1))
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Store predictions and labels
            probs = torch.sigmoid(outputs)
            # Reverted to 0.5 to reduce false positives
            preds = (probs > 0.5).float()
            train_preds.append(preds.cpu().detach().numpy())
            train_labels.append(labels.cpu().detach().numpy())
            
            # --- Cleanup to Free GPU Memory ---
            model.grad_cam_layer.stored_activations = None
            del loss, outputs, images, labels, masks
            # ----------------------------------
            
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []
        
        # logging.info("Val Loaders")
        with torch.no_grad():
            for batch in val_dataloader:
                images = batch["image"].to(DEVICE)
                labels = batch["labels"].to(DEVICE)
                masks = batch["mask"].to(DEVICE)
                
                # Apply Mask via Hook for validation consistency
                model.grad_cam_layer.current_mask = masks
                
                outputs = model(images)
                val_loss += criterion(outputs, labels.float().view(-1, 1)).item()
                
                # Store predictions and labels
                probs = torch.sigmoid(outputs)
                # Reverted threshold to 0.5
                preds = (probs > 0.5).float()
                val_preds.append(preds.cpu().detach().numpy())
                val_labels.append(labels.cpu().detach().numpy())
        
        # Turn off mask after loops
        model.grad_cam_layer.current_mask = None
        
        epoch_train_loss = running_loss/len(train_dataloader)
        if isinstance(val_loss, torch.Tensor):
            epoch_val_loss = val_loss.item()/len(val_dataloader)
        else:
            epoch_val_loss = val_loss/len(val_dataloader)
        
        # Calculate Metrics using sklearn
        train_preds = np.vstack(train_preds)
        train_labels = np.vstack(train_labels)
        val_preds = np.vstack(val_preds)
        val_labels = np.vstack(val_labels)
        
        t_prec = precision_score(train_labels, train_preds, average='macro', zero_division=0)
        t_rec = recall_score(train_labels, train_preds, average='macro', zero_division=0)
        v_prec = precision_score(val_labels, val_preds, average='macro', zero_division=0)
        v_rec = recall_score(val_labels, val_preds, average='macro', zero_division=0)
        
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_prec'].append(t_prec)
        history['val_prec'].append(v_prec)
        history['train_rec'].append(t_rec)
        history['val_rec'].append(v_rec)
        
        logging.info(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_train_loss:.4f}/{epoch_val_loss:.4f} | "
            f"Prec: {t_prec:.4f}/{v_prec:.4f} | Rec: {t_rec:.4f}/{v_rec:.4f}")
        
        # Step the scheduler
        if scheduler:
            scheduler.step(epoch_val_loss)
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), "cam_models/best_model.pth")
            logging.info("Saved Best Model")
            
    logging.info("Training Complete")
    torch.save(model.state_dict(), "cam_models/final_model.pth")
    logging.info("Saved Final Model")
    return history

def plot_model_statistics(history):
    # Plotting
    plt.figure(figsize=(18, 5))

    # Loss Plot
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Precision Plot
    plt.subplot(1, 3, 2)
    plt.plot(history['train_prec'], label='Training Precision')
    plt.plot(history['val_prec'], label='Validation Precision')
    plt.title('Precision Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Precision')
    plt.legend()
    plt.grid(True)

    # Recall Plot
    plt.subplot(1, 3, 3)
    plt.plot(history['train_rec'], label='Training Recall')
    plt.plot(history['val_rec'], label='Validation Recall')
    plt.title('Recall Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Recall')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    # SAVE instead of show
    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/training_metrics.png", dpi=300, bbox_inches="tight")
    plt.close()   # recommended when saving in training loops

def calculate_severity(image, heatmap, intensity_threshold=0.2, area_threshold=0.1):
    """
    intensity_threshold: Only count pixels that are > 20% (lowered from 0.6) of the maximum possible activation.
    area_threshold: If the 'hottest' pixel in the image is below this, the leaf is healthy.
    """
    # 1. Check the RAW activation strength before normalization
    # If the max value is tiny, it's just noise.
    if np.max(heatmap) < area_threshold:
        return 0.0 # Force severity to 0 for healthy images
    
    # 2. Normalize 0-1
    heatmap_norm = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    
    # --- Item 1: Zero-Out Low-Confidence Logic ---
    # Apply hard floor to ignore widespread low-level noise
    heatmap_norm[heatmap_norm < 0.4] = 0
    
    # 3. Apply binary threshold
    binary_mask = (heatmap_norm > intensity_threshold).astype(np.uint8)
    
    # --- Item 2: High-Pass Filter on the Mask (Denoising) ---
    # Remove noise smaller than a 5x5 area
    kernel = np.ones((5,5), np.uint8)
    clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    
    # 4. Calculate %
    severity = (np.count_nonzero(clean_mask) / clean_mask.size) * 100
    return severity

def run_zero_baseline_test(model, dataset, num_samples=50):
    logging.info(f"Running Zero-Baseline Test on {num_samples} Healthy images...")
    
    # Filter for healthy indices (Label 0)
    if hasattr(dataset, 'df'):
        # Assuming the second column is 'blight', where 0 is healthy
        healthy_df = dataset.df[dataset.df.iloc[:, 1] == 0]
        full_indices = healthy_df.index.tolist()
    else:
        # Fallback if accessed differently
        full_indices = []
        for i in range(len(dataset)):
            if dataset[i]["labels"].item() == 0:
                full_indices.append(i)
                if len(full_indices) >= num_samples * 2: # Optimization
                    break

    # Randomly sample
    if len(full_indices) > num_samples:
        healthy_indices = np.random.choice(full_indices, num_samples, replace=False)
    else:
        healthy_indices = full_indices

    severities = []
    model.eval()
    
    logging.info(f"Found {len(healthy_indices)} healthy samples.")
    
    # 1. Disable gradient tracking globally for the setup parts
    # We only enable it specifically for Grad-CAM
    for i, idx in enumerate(tqdm(healthy_indices, desc="Testing Healthy Samples")):
        img_data = dataset[idx]
        
        # Use a context manager to ensure we don't accidentally leak graphs
        with torch.set_grad_enabled(True): 
            image = img_data["image"].unsqueeze(0).to(DEVICE)
            fused_heatmap = np.zeros((224, 224), dtype=np.float32)

            # Determine layers
            if hasattr(model, 'features'):
                # ConvNeXt Tiny usually has 8 stages.
                # Use stages 5 and 7 for Multi-Scale CAM
                if len(model.features) >= 85:
                    current_layers = [model.features[5], model.features[7]] 
                else: 
                    current_layers = [model.features[-1]]
            else:
                # ResNet
                current_layers = [model.layer3, model.layer4]

            for layer in current_layers:
                grad_cam = GradCAM(model, layer)
                layer_cam = grad_cam(image, 0) # 0 for 'Healthy' score map activation
                
                if layer_cam.shape != (224, 224):
                    layer_cam = cv2.resize(layer_cam, (224, 224))
                fused_heatmap += layer_cam
                
                # 3. Explicit cleanup of Grad-CAM
                grad_cam.close()
                del grad_cam 
            
            cam_img = fused_heatmap / len(current_layers)
            
            # Normalization
            GLOBAL_MAX = 5.42 
            cam_img = np.clip(cam_img / GLOBAL_MAX, 0, 1)
            
            original_img_cv = cv2.imread(img_data["path"])
            original_img_cv = cv2.cvtColor(original_img_cv, cv2.COLOR_BGR2RGB)
            h, w, _ = original_img_cv.shape
            heatmap_large = cv2.resize(cam_img, (w, h))
            
            sev = calculate_severity(original_img_cv, heatmap_large)
            severities.append(sev)

            # 4. FINAL CLEANUP PER ITERATION
            # Clear gradients and delete tensors to force VRAM release
            model.zero_grad(set_to_none=True)
            del image, layer_cam, fused_heatmap, cam_img, heatmap_large, original_img_cv
            
            # Empty cache every 10 images to prevent fragmentation
            if i % 10 == 0:
                torch.cuda.empty_cache()

    mean_sev = np.mean(severities)
    max_sev = np.max(severities)
    
    logging.info(f"\nZero-Baseline Results:")
    logging.info(f"Mean Severity on Healthy: {mean_sev:.2f}% (Target: < 1%)")
    logging.info(f"Max Severity on Healthy: {max_sev:.2f}%")
    
    return severities

def get_severity_annotations(model, dataloaders, device):
    """
    Iterates through provided dataloaders and calculates severity for blighted leaves.
    """
    model.eval()
    blighted_data = []
    healthy_data = []
    
    # We use GradCAM logic to get the heatmaps for severity calculation
    # Ensure the model is on the correct device
    model.to(device)

    print(f"Starting annotation for {len(dataloaders)} split(s)...")

    for loader_name, loader in dataloaders.items():
        print(f"Processing {loader_name}...")
        for batch in tqdm(loader):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)  # Leaf masks generated by your dataset class
            labels = batch["labels"].to(device).view(-1)
            paths = batch["path"]
            
            # 1. Forward pass to get activations (using your existing hook logic)
            with torch.no_grad():
                _ = model(images)
                # Access the activations stored by 'apply_mask_hook' in your Grad-CAM layer
                # Assuming your model has 'grad_cam_layer' as defined in your notebook
                # If not, we can use the mean of the last feature map:
                activations = model.grad_cam_layer.stored_activations
            
            # 2. Process each image in the batch
            for i in range(images.size(0)):
                path = paths[i]
                label = labels[i].item()
                
                if label == 1: # Blighted
                    # Generate heatmap for this specific image from activations
                    # Mean across channels, then normalize
                    act = activations[i].mean(dim=0).cpu().numpy()
                    
                    # Normalize heatmap 0-1
                    act_min, act_max = act.min(), act.max()
                    heatmap = (act - act_min) / (act_max - act_min + 1e-8)
                    
                    # Resize heatmap to 224x224 (image size)
                    heatmap_resized = cv2.resize(heatmap, (224, 224))
                    
                    # Apply the leaf mask (to ignore background noise)
                    leaf_mask = masks[i].cpu().numpy().squeeze()
                    masked_heatmap = heatmap_resized * leaf_mask
                    
                    # Calculate Severity:
                    # Threshold the heatmap (e.g., pixels > 0.5 intensity are considered 'blighted')
                    blighted_pixels = np.sum(masked_heatmap > 0.5)
                    total_leaf_pixels = np.sum(leaf_mask > 0.5)
                    
                    severity_score = (blighted_pixels / (total_leaf_pixels + 1e-8)) * 100
                    
                    blighted_data.append({
                        "filepath": path,
                        "severity_score": severity_score,
                        "split": loader_name
                    })
                else: # Healthy
                    healthy_data.append({
                        "filepath": path,
                        "severity_score": 0.0,
                        "split": loader_name
                    })

    return pd.DataFrame(blighted_data), pd.DataFrame(healthy_data)

if __name__ == "__main__":
    
    # --- Logging Setup ---
    os.makedirs("logs", exist_ok=True)
    
    # Configure logging to write to both file and console
    logging.basicConfig(
        level=logging.INFO,
        format='%(message)s', # Scanter format for cleaner log
        handlers=[
            logging.FileHandler("logs/WSSS_training_log.txt", mode='a'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    ROOT_FOLDER = "filtered_dataset"

    images_path = {}
    if os.path.exists(ROOT_FOLDER):
        all_folders = os.listdir(ROOT_FOLDER)
        for item in all_folders:
            full_path = os.path.join(ROOT_FOLDER, item)
            if os.path.isdir(full_path):
                images_path[item] = get_all_image_paths(full_path)

    all_paths = [individual for item in images_path.values() for individual in item]
    blighted = [1 if "blight" in path.lower() else 0 for path in all_paths]
    logging.info(f"Total images: {len(all_paths)}")
    num_blighted = sum(blighted)
    total_images = len(blighted)
    
    num_blighted = sum(blighted)
    total_samples = len(all_paths)
    fraction = num_blighted / total_samples

    logging.info(f"Total samples: {total_samples}")
    logging.info(f"Blighted samples: {num_blighted}")
    logging.info(f"Fraction of blighted samples: {fraction:.4f}")

    df = pd.DataFrame({
        "path": all_paths, 
        "blight": blighted
    })
    os.makedirs("csv", exist_ok=True)
    csv_file_path = os.path.join("csv", f"{ROOT_FOLDER}.csv")
    df.to_csv(csv_file_path, index=False)
    
    
    df = pd.read_csv(csv_file_path)

    logging.info("Ensuring no duplicates in the source data")
    df = df.drop_duplicates(subset=["path"])

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # Verify no overlap
    assert len(set(train_df["path"]) & set(test_df["path"])) == 0, "Overlap detected between train and test splits!"

    train_path = os.path.join("csv", "train_split.csv")
    test_path =  os.path.join("csv", "test_split.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    logging.info("Split complete. No duplicates found between sets.")
    
    train_dataset = ImageDataset(csv_file=train_path, is_train=True)
    test_dataset = ImageDataset(csv_file=test_path, is_train=False)
    
    train_dataloader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    collate_fn=None)

    val_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=None)
    
    MODEL = get_model()

    # Calculate weights: Healthy / Blighted
    # Correct formula: num_neg / num_pos
    # Total samples: 8150, Blighted: 5984, Healthy: 2166
    # Manually lowered weight to reduce aggressive flagging of healthy leaves
    weight = torch.tensor([0.25]).to(DEVICE)
    # Original: weight = torch.tensor([2166 / 5984]).to(DEVICE) 
    
    LOSS_FNC = FocalLoss(alpha=0.2, gamma=2.0)
    # LOSS_FNC = nn.BCEWithLogitsLoss(pos_weight=weight) # Replaced

    OPTIMIZER = optim.SGD(MODEL.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)

    SCHEDULER = optim.lr_scheduler.ReduceLROnPlateau(OPTIMIZER, 'min', patience=2)
    
    history = train_model(
        MODEL, 
        train_dataloader=train_dataloader, 
        val_dataloader=val_dataloader, 
        criterion=LOSS_FNC, 
        optimizer=OPTIMIZER,
        epochs=8, 
        scheduler=SCHEDULER)
    
    plot_model_statistics(history)
    
    MODEL = None
    torch.cuda.empty_cache()
    MODEL = get_model()
    MODEL.load_state_dict(torch.load('cam_models/best_model.pth'))
    
    MODEL.eval()

    # Pick a sample
    img_idx = 100
    image, label = test_dataset[img_idx]["image"], test_dataset[img_idx]["labels"]

    input_tensor = image.unsqueeze(0).to(DEVICE)

    # --- Multi-Scale CAM Setup ---
    # Define Layers for Multi-Scale CAM (Combine heatmaps from intermediate and final layers)
    layers_to_fuse = []
    if hasattr(MODEL, 'features'):
        # ConvNeXt: Use stage 3 (features[5]) and stage 4 (features[7])
        logging.info("Using Multi-Scale CAM (ConvNeXt Stage 3 + 4)")
        if len(MODEL.features) >= 8:
            layers_to_fuse = [MODEL.features[5], MODEL.features[7]]
        else:
            layers_to_fuse = [MODEL.features[-1]]
    else:
        # ResNet: Use layer3 and layer4
        logging.info("Using Multi-Scale CAM (ResNet Layer 3 + 4)")
        layers_to_fuse = [MODEL.layer3, MODEL.layer4]

    # Forward pass to get probabilities for class selection
    output = MODEL(input_tensor)
    # Since output is [N, 1], class_idx 0 corresponds to the single logit output
    class_idx = 0

    # Calculate probability for display
    probs = torch.sigmoid(output)
    # UPDATED THRESHOLD: 0.2 for inference
    predicted_class = (probs > 0.2).int().item()
    
    # Generate Multi-Scale CAM
    fused_heatmap = np.zeros((224, 224), dtype=np.float32)

    for layer in layers_to_fuse:
        # Initialize GradCAM for specific layer
        grad_cam = GradCAM(MODEL, layer)
        
        # Generate CAM for this layer
        layer_cam = grad_cam(input_tensor, class_idx)
        
        # Resize to common dimensions (224x224) if needed
        if layer_cam.shape != (224, 224):
            layer_cam = cv2.resize(layer_cam, (224, 224))
            
        fused_heatmap += layer_cam
        
        # Clean up hooks
        grad_cam.close()

    # Average the heatmaps
    cam_img = fused_heatmap / len(layers_to_fuse)

    # Step 2: Global Heatmap Normalization
    # Re-Normalize combined map using fixed scale to avoid amplifying noise in healthy images
    # To calibrate GLOBAL_MAX:
    # 1. Run a few hundred "Blight" images through the trained model.
    # 2. Collect the max activation value for each image.
    # 3. GLOBAL_MAX = np.percentile(max_values, 95)
    # Using placeholder/example value:
    GLOBAL_MAX = 5.42 
    cam_img = np.clip(cam_img / GLOBAL_MAX, 0, 1) # Normalizes and clips to 0-1 range
    
    heatmap = cv2.resize(cam_img, (224, 224))
    
    # Get path and prediction from the dataset/index
    img_path = test_dataset[img_idx]["path"]
    class_names = ["Healthy", "Blight"] # Based on typical ordering; check your dataset columns to be sure

    # Use predicted_class if defined (from previous cell), otherwise fallback to class_idx
    pred_idx = predicted_class if 'predicted_class' in locals() else class_idx
    prediction = class_names[pred_idx] if pred_idx < len(class_names) else f"Class {pred_idx}"

    original_img = cv2.imread(img_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    height, width, _ = original_img.shape

    # Resize CAM to original image size
    heatmap_large = cv2.resize(cam_img, (width, height))

    # --- Step 1: Condition Severity on Classification Confidence ---
    # Only calculate severity if image is predicted as Blight with High Confidence
    severity_percentage = 0.0
    # Ensure we have the probs from inference
    if 'probs' in locals():
        conf = probs.item()
        # predicted_class 1 is Blight
        if predicted_class == 1 and conf > 0.7:
            severity_percentage = calculate_severity(original_img, heatmap_large)
        else:
            severity_percentage = 0.0
    else:
        # Fallback to old behavior if no context
        severity_percentage = calculate_severity(original_img, heatmap_large)

    logging.info(f"Severity Score: {severity_percentage:.2f}%")
    # ------------------------------

    # Convert heatmap to a color "jet" map (Red = High Activation)
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_large), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend original image with heatmap
    overlay = cv2.addWeighted(original_img, 0.5, heatmap_color, 0.5, 0)
    
    run_zero_baseline_test(MODEL, test_dataset)
    
    MODEL = get_model()
    # Define the loaders to process
    loaders_to_process = {
        "train": train_dataloader,
        "test": val_dataloader
    }

    # Ensure model is loaded with best weights
    MODEL.load_state_dict(torch.load("cam_models/best_model.pth"))

    # Run the annotation
    df_blighted, df_healthy = get_severity_annotations(MODEL, loaders_to_process, DEVICE)

    # Save to separate CSV files
    os.makedirs("csv", exist_ok=True)
    df_blighted.to_csv(os.path.join("csv", "blighted_severity_scores.csv"), index=False)
    df_healthy.to_csv(os.path.join("csv", "healthy_leaf_paths.csv"), index=False)

    print("\nSuccess!")
    print(f"Total Blighted Annotations: {len(df_blighted)}")
    print(f"Total Healthy Annotations: {len(df_healthy)}")