import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg') # 加上这一行，防止在某些 Mac 环境下弹出窗口报错
import matplotlib.pyplot as plt

# --- 1. 基础配置与你计算出的数值 ---
MEAN = [0.5547689199447632, 0.45078638195991516, 0.34349215030670166]
STD  = [0.2653282880783081, 0.26770952343940735, 0.2748994827270508]
BATCH_SIZE = 128
EPOCHS = 15
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu") # 优化 Mac 运行速度

# --- 2. 数据准备 ---
train_transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(100, padding=12),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

val_transform = transforms.Compose([
    transforms.Resize((100, 100)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD)
])

train_set = datasets.ImageFolder('./data/training', transform=train_transform)
val_set = datasets.ImageFolder('./data/validation', transform=val_transform)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# --- 3. 训练函数 ---
def train_model(lr):
    print(f"\n🚀 开始训练，学习率 LR = {lr}")
    
    # 加载 EfficientNet-B0 
    model = models.efficientnet_b0(weights=None) 
    # 修改最后分类层以匹配 Food-11 的 11 个类别
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 11)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    # 使用 SGD，momentum=0.9 
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(EPOCHS):
        model.train()
        train_loss, train_correct = 0, 0
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            train_correct += torch.sum(preds == labels.data)

        # 验证集评估
        model.eval()
        val_loss, val_correct = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                val_correct += torch.sum(preds == labels.data)

        # 计算平均值
        # --- 修改后的计算平均值部分 ---
        history['train_loss'].append(train_loss / len(train_set))
        # 直接使用 .item() 即可，不需要 .double()
        history['train_acc'].append(train_correct.item() / len(train_set)) 
        
        history['val_loss'].append(val_loss / len(val_set))
        history['val_acc'].append(val_correct.item() / len(val_set))
        
        print(f"LR {lr} - Loss: {history['train_loss'][-1]:.4f}, Acc: {history['train_acc'][-1]:.4f}")
    return history

# --- 4. 运行三个实验 ---
lr_list = [0.1, 0.025, 0.001]
all_results = {}

if __name__ == '__main__':
    for lr in lr_list:
        all_results[lr] = train_model(lr)

    # --- 5. 绘图 (作业要求) [cite: 24, 49] ---
    plt.figure(figsize=(12, 5))
    
    # 绘制 Accuracy 曲线
    plt.subplot(1, 2, 1)
    for lr in lr_list:
        plt.plot(all_results[lr]['val_acc'], label=f'LR={lr}')
    plt.title('Validation Accuracy')
    plt.xlabel('Epochs')
    plt.legend()

    # 绘制 Loss 曲线
    plt.subplot(1, 2, 2)
    for lr in lr_list:
        plt.plot(all_results[lr]['val_loss'], label=f'LR={lr}')
    plt.title('Validation Loss')
    plt.xlabel('Epochs')
    plt.legend()

    plt.savefig('learning_rate_comparison2.png')
    plt.show()
    print("✅ 实验完成！图表已保存为 learning_rate_comparison2.png")