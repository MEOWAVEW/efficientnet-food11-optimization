import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
import argparse

# --- 1. 严格对齐训练配置 ---
parser = argparse.ArgumentParser(description="Evaluate the trained EfficientNet-B0 on the hold-out test set.")
parser.add_argument("--model_path", default="results/model_final_epoch_300.pth",
                    help="Path to the trained checkpoint (weights are not included in this repo).")
parser.add_argument("--test_dir", default="data/evaluation",
                    help="Path to the Food-11 test/evaluation directory.")
args = parser.parse_args()

MODEL_PATH = args.model_path
TEST_DIR = args.test_dir
BATCH_SIZE = 128
NUM_CLASSES = 11  # 训练代码中定义为 11

# 必须使用你训练代码中定义的 MEAN 和 STD
MEAN, STD = [0.5548, 0.4508, 0.3435], [0.2233, 0.2334, 0.2323]

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def run_aligned_evaluation():
    # --- 2. 预处理 (必须与 val_transform 完全一致) ---
    eval_transform = transforms.Compose([
        transforms.Resize((100, 100)), # 关键：必须是 100x100
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    # 加载测试集
    try:
        test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=eval_transform)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        print(f"📦 Evaluation Set: {len(test_dataset)} images found.")
    except Exception as e:
        print(f"❌ Dataset Error: {e}")
        return

    # --- 3. 初始化并加载模型 ---
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    
    try:
        # 使用 weights_only=True 是更安全的做法
        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)
        print(f"✅ Weights aligned and loaded.")
    except Exception as e:
        print(f"❌ Load Error: {e}")
        return

    model = model.to(device)
    model.eval()

    # --- 4. 开启推理 ---
    correct = 0
    total = 0
    
    print("🚀 Running inference...")
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            _, predicted = torch.max(outputs, 1)
            total += lbls.size(0)
            correct += (predicted == lbls).sum().item()

    final_acc = 100 * correct / total
    
    print("\n" + "="*45)
    print(f"🎯 FINAL ALIGNED TEST ACCURACY: {final_acc:.2f}%")
    print("="*45)
    
    return final_acc

if __name__ == "__main__":
    run_aligned_evaluation()
