#!/usr/bin/env python3
"""
Train a neural network on a dataset of images from udacity download at https://s3.amazonaws.com/content.udacity-data.com/nd089/flower_data.tar.gz.
Usage: python train.py data_directory [options]
"""

import argparse
import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
from collections import OrderedDict

def get_input_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train a neural network on images')
    
    parser.add_argument('data_dir', type=str, help='Path to data directory')
    parser.add_argument('--save_dir', type=str, default='.', help='Directory to save checkpoints')
    parser.add_argument('--arch', type=str, default='vgg16', choices=['vgg16', 'resnet18'], 
                        help='Model architecture (vgg16 or resnet18)')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden_units', type=int, default=4096, help='Number of hidden units')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--gpu', action='store_true', help='Use GPU for training')
    
    return parser.parse_args()

def load_data(data_dir):
    """Load and transform the data."""
    train_dir = data_dir + '/train'
    valid_dir = data_dir + '/valid'
    
    train_transforms = transforms.Compose([
        transforms.RandomRotation(30),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    valid_transforms = transforms.Compose([
        transforms.Resize(255),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_data = datasets.ImageFolder(train_dir, transform=train_transforms)
    valid_data = datasets.ImageFolder(valid_dir, transform=valid_transforms)
    
    trainloader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
    validloader = torch.utils.data.DataLoader(valid_data, batch_size=64)
    
    return trainloader, validloader, train_data

def build_model(arch, hidden_units):
    """Build the model with a custom classifier."""
    if arch == 'vgg16':
        model = models.vgg16(weights='IMAGENET1K_V1')
        input_size = 25088
    elif arch == 'resnet18':
        model = models.resnet18(weights='IMAGENET1K_V1')
        input_size = 512
    
    # Freeze parameters
    for param in model.parameters():
        param.requires_grad = False
    
    # Build classifier
    classifier = nn.Sequential(OrderedDict([
        ('fc1', nn.Linear(input_size, hidden_units)),
        ('relu1', nn.ReLU()),
        ('dropout1', nn.Dropout(0.2)),
        ('fc2', nn.Linear(hidden_units, 512)),
        ('relu2', nn.ReLU()),
        ('dropout2', nn.Dropout(0.2)),
        ('fc3', nn.Linear(512, 102)),
        ('output', nn.LogSoftmax(dim=1))
    ]))
    
    if arch == 'vgg16':
        model.classifier = classifier
    elif arch == 'resnet18':
        model.fc = classifier
    
    return model

def train_model(model, trainloader, validloader, criterion, optimizer, epochs, device):
    """Train the model."""
    model.to(device)
    steps = 0
    print_every = 20
    
    print(f"Training on {device}...")
    
    for epoch in range(epochs):
        running_loss = 0
        model.train()
        
        for inputs, labels in trainloader:
            steps += 1
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if steps % print_every == 0:
                model.eval()
                valid_loss = 0
                accuracy = 0
                
                with torch.no_grad():
                    for inputs, labels in validloader:
                        inputs, labels = inputs.to(device), labels.to(device)
                        outputs = model(inputs)
                        batch_loss = criterion(outputs, labels)
                        valid_loss += batch_loss.item()
                        
                        ps = torch.exp(outputs)
                        top_p, top_class = ps.topk(1, dim=1)
                        equals = top_class == labels.view(*top_class.shape)
                        accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
                
                print(f"Epoch {epoch+1}/{epochs}.. "
                      f"Train loss: {running_loss/print_every:.3f}.. "
                      f"Valid loss: {valid_loss/len(validloader):.3f}.. "
                      f"Valid accuracy: {accuracy/len(validloader):.3f}")
                
                running_loss = 0
                model.train()
    
    return model

def save_checkpoint(model, train_data, arch, hidden_units, epochs, save_dir):
    """Save the model checkpoint."""
    model.class_to_idx = train_data.class_to_idx
    
    checkpoint = {
        'arch': arch,
        'hidden_units': hidden_units,
        'classifier': model.classifier if arch == 'vgg16' else model.fc,
        'state_dict': model.state_dict(),
        'class_to_idx': model.class_to_idx,
        'epochs': epochs
    }
    
    filepath = f"{save_dir}/checkpoint.pth"
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")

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
    
    print(f"Using device: {device}")
    print(f"Architecture: {args.arch}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Hidden units: {args.hidden_units}")
    print(f"Epochs: {args.epochs}")
    
    # Load data
    trainloader, validloader, train_data = load_data(args.data_dir)
    
    # Build models from datasets
    model = build_model(args.arch, args.hidden_units)
    
    # Define criterion and optimizer
    criterion = nn.NLLLoss()
    if args.arch == 'vgg16':
        optimizer = optim.Adam(model.classifier.parameters(), lr=args.learning_rate)
    else:
        optimizer = optim.Adam(model.fc.parameters(), lr=args.learning_rate)
    
    # Train
    model = train_model(model, trainloader, validloader, criterion, optimizer, args.epochs, device)
    
    # Save checkpoint
    save_checkpoint(model, train_data, args.arch, args.hidden_units, args.epochs, args.save_dir)
    
    print("Training complete!")

if __name__ == '__main__':
    main()