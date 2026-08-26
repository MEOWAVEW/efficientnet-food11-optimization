import torch
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

def compute_mean_std(train_dir):
    """
    第一步：计算训练集的均值和标准差 (作业要求 2)
    """
    # 按照作业要求：调整大小为 100x100
    temp_transform = transforms.Compose([
        transforms.Resize((100, 100)),
        transforms.ToTensor()
    ])
    
    dataset = datasets.ImageFolder(root=train_dir, transform=temp_transform)
    # 使用 num_workers=0 以确保在 Mac 上最稳妥地运行
    loader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)

    print("正在计算训练集的均值 (Mean) 和标准差 (Std)... 这可能需要 1-2 分钟。")
    
    cnt = 0
    fst_moment = torch.empty(3)
    snd_moment = torch.empty(3)

    for images, _ in tqdm(loader):
        b, c, h, w = images.shape
        nb_pixels = b * h * w
        sum_ = torch.sum(images, dim=[0, 2, 3])
        sum_of_square = torch.sum(images ** 2, dim=[0, 2, 3])
        fst_moment = (cnt * fst_moment + sum_) / (cnt + nb_pixels)
        snd_moment = (cnt * snd_moment + sum_of_square) / (cnt + nb_pixels)
        cnt += nb_pixels

    mean = fst_moment
    std = torch.sqrt(snd_moment - fst_moment ** 2)
    
    return mean.tolist(), std.tolist()

if __name__ == '__main__':
    # --- 路径设置 ---
    # 请确保你已经运行过 organize_data.py，且路径指向包含子文件夹的 training 目录
    TRAIN_DIR = './data/training' 
    
    if not os.path.exists(TRAIN_DIR):
        print(f"错误：找不到路径 {TRAIN_DIR}。请检查文件夹位置。")
    else:
        # 1. 计算均值和标准差
        mean, std = compute_mean_std(TRAIN_DIR)
        print(f"\n--- 实验报告需要填写的数值 ---")
        print(f"Mean: {mean}")
        print(f"Std:  {std}")
        print(f"------------------------------\n")

        # 2. 定义作业要求的最终数据增强流水线
        # 这段代码你应该展示在你的报告中
        final_train_transform = transforms.Compose([
            transforms.Resize((100, 100)),                # 调整分辨率
            transforms.RandomHorizontalFlip(p=0.5),       # 随机水平翻转
            transforms.RandomCrop(100, padding=12),        # 12像素零填充后裁剪 100x100
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)       # 使用计算出的数值归一化
        ])
        
        print("✅ Section 2 的预处理流程已准备就绪。")