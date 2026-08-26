import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import json
import os
from tqdm import tqdm

# --- 基础配置 ---
BEST_LR = 0.025 # Section 3 确定的最佳学习率
MEAN = [0.5547689199447632, 0.45078638195991516, 0.34349215030670166]
STD  = [0.2653282880783081, 0.26770952343940735, 0.2748994827270508]
BATCH_SIZE = 128
EPOCHS = 300
DEVICE = torch.device("mps") # 强制使用 M4 芯片加速

# 数据预处理 (保持不变)
transform_train = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(100, padding=12),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

transform_val = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

train_set = datasets.ImageFolder('./data/training', transform=transform_train)
val_set = datasets.ImageFolder('./data/validation', transform=transform_val)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

def train_exp(use_scheduler=False, name="exp"):
    print(f"\n开始实验: {name}")
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 11)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=BEST_LR, momentum=0.9)
    
    # 余弦退火调度器：T_max 为总轮数，eta_min 为最终学习率 (0)
    scheduler = None
    if use_scheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0)

    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

    for epoch in range(EPOCHS):
        model.train()
        t_loss, t_correct = 0, 0
        for images, labels in tqdm(train_loader, desc=f"{name} Epoch {epoch+1}/{EPOCHS}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            t_loss += loss.item() * images.size(0)
            t_correct += (outputs.argmax(1) == labels).sum().item()
        
        if scheduler:
            scheduler.step()

        # 验证
        model.eval()
        v_loss, v_correct = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                v_loss += loss.item() * images.size(0)
                v_correct += (outputs.argmax(1) == labels).sum().item()

        history['train_acc'].append(t_correct / len(train_set))
        history['val_acc'].append(v_correct / len(val_set))
        history['train_loss'].append(t_loss / len(train_set))
        history['val_loss'].append(v_loss / len(val_set))
        
        # 每 50 轮打印一次进度
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Val Acc = {history['val_acc'][-1]:.4f}")

    return history

if __name__ == '__main__':
    # 实验 1: 固定学习率
    hist_const = train_exp(use_scheduler=False, name="Constant_LR")
    # 实验 2: 余弦退火
    hist_cosine = train_exp(use_scheduler=True, name="Cosine_Annealing")

    # 保存数据
    with open('section4_results.json', 'w') as f:
        json.dump({'constant': hist_const, 'cosine': hist_cosine}, f)
    print("实验数据已保存。")