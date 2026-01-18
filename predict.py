#!/usr/bin/env python3
"""
Predict flower name from an image.
Usage: python predict.py image_path checkpoint [options]
"""

import argparse
import torch
from torch import nn
from torchvision import models
from collections import OrderedDict
from PIL import Image
import numpy as np
import json

def get_input_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Predict flower name from image')
    
    parser.add_argument('image_path', type=str, help='Path to image')
    parser.add_argument('checkpoint', type=str, help='Path to checkpoint')
    parser.add_argument('--top_k', type=int, default=5, help='Return top K predictions')
    parser.add_argument('--category_names', type=str, default='cat_to_name.json', 
                        help='JSON file mapping categories to names')
    parser.add_argument('--gpu', action='store_true', help='Use GPU for inference')
    
    return parser.parse_args()

def load_checkpoint(filepath, device):
    """Load a checkpoint and rebuild the model."""
    checkpoint = torch.load(filepath, map_location=device)
    
    arch = checkpoint['arch']
    
    if arch == 'vgg16':
        model = models.vgg16(weights='IMAGENET1K_V1')
        model.classifier = checkpoint['classifier']
    elif arch == 'resnet18':
        model = models.resnet18(weights='IMAGENET1K_V1')
        model.fc = checkpoint['classifier']
    
    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']
    
    return model

def process_image(image_path):
    """Process an image for the model."""
    img = Image.open(image_path)
    
    # Resize
    if img.width > img.height:
        img.thumbnail((10000, 256))
    else:
        img.thumbnail((256, 10000))
    
    # Center crop
    left = (img.width - 224) / 2
    top = (img.height - 224) / 2
    right = left + 224
    bottom = top + 224
    img = img.crop((left, top, right, bottom))
    
    # Normalize
    np_image = np.array(img) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np_image = (np_image - mean) / std
    
    # Reorder dimensions
    np_image = np_image.transpose((2, 0, 1))
    
    return np_image

def predict(image_path, model, device, topk=5):
    """Predict the class of an image."""
    model.eval()
    model.to(device)
    
    img = process_image(image_path)
    img_tensor = torch.from_numpy(img).type(torch.FloatTensor)
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
    
    ps = torch.exp(output)
    top_p, top_idx = ps.topk(topk, dim=1)
    
    top_p = top_p.cpu().numpy()[0]
    top_idx = top_idx.cpu().numpy()[0]
    
    idx_to_class = {val: key for key, val in model.class_to_idx.items()}
    top_classes = [idx_to_class[idx] for idx in top_idx]
    
    return top_p, top_classes

def main():
    args = get_input_args()
    
    # Set device
    if args.gpu:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            print("GPU not available, using CPU")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    
    # Load model
    model = load_checkpoint(args.checkpoint, device)
    
    # Load category names
    with open(args.category_names, 'r') as f:
        cat_to_name = json.load(f)
    
    # Make predictions from training models
    probs, classes = predict(args.image_path, model, device, args.top_k)
    
    # Get flower names
    flower_names = [cat_to_name[cls] for cls in classes]
    
    # Print results for review
    print("\n--- Prediction Results ---")
    print(f"Image: {args.image_path}\n")
    
    for i in range(len(flower_names)):
        print(f"{i+1}. {flower_names[i]}: {probs[i]*100:.2f}%")
    
    print(f"\nMost likely: {flower_names[0]} ({probs[0]*100:.2f}%)")

if __name__ == '__main__':
    main()