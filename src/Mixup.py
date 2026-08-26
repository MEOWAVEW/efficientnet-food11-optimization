import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import json
import os
import numpy as np

# --- 1. Mixup 核心函数 (放在全局) ---
def mixup_data(x, y, alpha=0.2, device='cpu'):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# --- 2. 主执行模块 ---
if __name__ == '__main__':
    # 配置
    BATCH_SIZE = 128
    EPOCHS = 300
    BEST_LR = 0.025
    WD = 1e-4          # Section 5 最佳参数
    MIXUP_ALPHA = 0.2  # Section 7 参数
    DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    MEAN, STD = [0.5548, 0.4508, 0.3435], [0.2233, 0.2334, 0.2323]

    train_transform = transforms.Compose([
        transforms.Resize((100, 100)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(100, padding=12),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    val_transform = transforms.Compose([
        transforms.Resize((100, 100)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    train_set = datasets.ImageFolder('/Users/gyq/Desktop/AI6103_HW/data/training', transform=train_transform)
    val_set = datasets.ImageFolder('/Users/gyq/Desktop/AI6103_HW/data/validation', transform=val_transform)
    
    # 针对 M4 Air 16G 优化的 DataLoader
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, 
                              num_workers=2, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, 
                            num_workers=2, pin_memory=True, persistent_workers=True)

    # 初始化模型
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 11)
    model = model.to(DEVICE)

    # 优化器加入 WD
    optimizer = optim.SGD(model.parameters(), lr=BEST_LR, momentum=0.9, weight_decay=WD)
    criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}

    print(f"🔥 开启终极实验 | 设备: {DEVICE} | WD: {WD} | Mixup: {MIXUP_ALPHA}")

    for epoch in range(EPOCHS):
        # 训练阶段
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            
            # Mixup 应用
            imgs, lbls_a, lbls_b, lam = mixup_data(imgs, lbls, MIXUP_ALPHA, DEVICE)
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = mixup_criterion(criterion, outputs, lbls_a, lbls_b, lam)
            loss.backward()
            optimizer.step()
            
            t_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            t_total += lbls.size(0)
            # 计算 Mixup 训练准确率
            t_correct += (lam * predicted.eq(lbls_a).sum().item() + 
                          (1 - lam) * predicted.eq(lbls_b).sum().item())
        
        # 验证阶段
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                v_loss += loss.item() * imgs.size(0)
                v_correct += (outputs.argmax(1) == lbls).sum().item()
                v_total += lbls.size(0)
        
        # 更新与记录
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()
        
        if torch.backends.mps.is_available():
            torch.mps.empty_cache() # 保持 M4 内存稳健
            
        history['train_loss'].append(t_loss / t_total)
        history['train_acc'].append(t_correct / t_total)
        history['val_loss'].append(v_loss / v_total)
        history['val_acc'].append(v_correct / v_total)
        history['lr'].append(current_lr)
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Val Acc: {history['val_acc'][-1]:.4f} | LR: {current_lr:.6f}")

        if (epoch + 1) % 50 == 0:
            torch.save(model.state_dict(), f'model_final_epoch_{epoch+1}.pth')

    # 保存与绘图
    with open('final_optimized_history.json', 'w') as f:
        json.dump(history, f)

    plt.style.use('seaborn-v0_8-paper')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
    epochs_range = range(1, EPOCHS + 1)

    ax1.plot(epochs_range, history['train_loss'], label='Train (Mixup)', alpha=0.8)
    ax1.plot(epochs_range, history['val_loss'], label='Val', alpha=0.8)
    ax1.set_title('Loss Curves (WD + Mixup)')
    ax1.legend()

    ax2.plot(epochs_range, history['train_acc'], label='Train (Mixup)', alpha=0.8)
    ax2.plot(epochs_range, history['val_acc'], label='Val', alpha=0.8)
    ax2.set_title('Accuracy Curves (WD + Mixup)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig('final_optimized_curves.png')
    plt.show()