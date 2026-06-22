import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import time
import os

def get_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

# Manual implementations
def cross_correlation_2d(X, K):
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i:i + h, j:j + w] * K).sum()
    return Y

def pool_2d(X, pool_size, mode='max'):
    p_h, p_w = pool_size
    Y = torch.zeros((X.shape[0] - p_h + 1, X.shape[1] - p_w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            if mode == 'max':
                Y[i, j] = X[i:i + p_h, j:j + p_w].max()
            elif mode == 'avg':
                Y[i, j] = X[i:i + p_h, j:j + p_w].mean()
    return Y

class ImprovedLeNet(nn.Module):
    def __init__(self, num_classes=10):
        super(ImprovedLeNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class ImageMLP(nn.Module):
    def __init__(self, input_size=784, num_classes=10):
        super(ImageMLP, self).__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.model(x)

def train_cnn():
    device = get_device()
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    
    trainset = torchvision.datasets.FashionMNIST(root='./DeepLearning_Project/data', train=True, download=True, transform=transform)
    trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
    
    testset = torchvision.datasets.FashionMNIST(root='./DeepLearning_Project/data', train=False, download=True, transform=transform)
    testloader = DataLoader(testset, batch_size=64, shuffle=False)
    
    # Train CNN
    cnn = ImprovedLeNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(cnn.parameters(), lr=0.001)
    
    print("Training CNN...")
    cnn.train()
    for epoch in range(2): # Short for demo
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = cnn(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
    # Train MLP for comparison
    mlp = ImageMLP().to(device)
    optimizer_mlp = optim.Adam(mlp.parameters(), lr=0.001)
    print("Training MLP...")
    mlp.train()
    for epoch in range(2):
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer_mlp.zero_grad()
            outputs = mlp(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_mlp.step()

    # Save models
    torch.save(cnn.state_dict(), 'DeepLearning_Project/models/cnn_fashion.pth')
    torch.save(mlp.state_dict(), 'DeepLearning_Project/models/mlp_fashion.pth')
    print("Part II completed successfully.")

if __name__ == "__main__":
    train_cnn()
