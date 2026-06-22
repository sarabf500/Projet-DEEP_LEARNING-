import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

class MLP_Sequential(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, dropout_prob=0.2):
        super(MLP_Sequential, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size2, output_size),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)

class CustomMLP(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size, dropout_prob=0.2):
        super(CustomMLP, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout_prob)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout_prob)
        self.fc3 = nn.Linear(hidden_size2, output_size)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.sigmoid(x)
        return x

def initialize_weights(model, init_type='xavier'):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if init_type == 'normal':
                nn.init.normal_(m.weight, mean=0, std=0.01)
            elif init_type == 'constant':
                nn.init.constant_(m.weight, 0.1)
            elif init_type == 'xavier':
                nn.init.xavier_uniform_(m.weight)
            nn.init.constant_(m.bias, 0)

def train_model(model, X_train, y_train, X_val, y_val, epochs=100, lr=0.001):
    device = get_device()
    model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    val_losses = []
    
    start_time = time.time()
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train.to(device))
        loss = criterion(outputs, y_train.to(device))
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())
        
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val.to(device))
            val_loss = criterion(val_outputs, y_val.to(device))
            val_losses.append(val_loss.item())
            
    end_time = time.time()
    return train_losses, val_losses, end_time - start_time

def evaluate_model(model, X_test, y_test):
    device = get_device()
    model.to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(X_test.to(device))
        y_pred = (outputs > 0.5).float().cpu().numpy()
        y_prob = outputs.cpu().numpy()
        
    y_true = y_test.numpy()
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred),
        'cm': confusion_matrix(y_true, y_pred),
        'fpr': None, 'tpr': None, 'auc': None
    }
    
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    metrics['fpr'], metrics['tpr'], metrics['auc'] = fpr, tpr, auc(fpr, tpr)
    
    return metrics

def run_part1():
    # Load Data
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target
    
    # Exploratory Analysis (Simulated for report)
    print("Dataset stats:")
    print(df.describe())
    
    # Preprocessing
    X = data.data
    y = data.target.reshape(-1, 1)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.FloatTensor(y_test)
    
    input_size = X_train.shape[1]
    hidden1, hidden2, output = 64, 32, 1
    
    # Comparison of Initializations
    results = {}
    for init in ['normal', 'constant', 'xavier']:
        model = CustomMLP(input_size, hidden1, hidden2, output)
        initialize_weights(model, init)
        train_l, val_l, duration = train_model(model, X_train_t, y_train_t, X_val_t, y_val_t)
        metrics = evaluate_model(model, X_test_t, y_test_t)
        results[init] = {'train_loss': train_l, 'val_loss': val_l, 'time': duration, 'metrics': metrics}
        
    # Visualizations
    plt.figure(figsize=(12, 5))
    for init in results:
        plt.plot(results[init]['train_loss'], label=f'Train {init}')
    plt.title('Loss curves by initialization')
    plt.legend()
    plt.savefig('DeepLearning_Project/results/figures/mlp_initialization_comparison.png')
    
    # Save best model
    torch.save(model.state_dict(), 'DeepLearning_Project/models/mlp_best.pth')
    print("Part I completed successfully.")

if __name__ == "__main__":
    run_part1()
