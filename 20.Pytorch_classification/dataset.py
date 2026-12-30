import torch
from torch.utils.data import Dataset
from torchvision import transforms

import random
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

DATA_PATH = Path(r"J:\Data\DL-Practice")

class Garbage_Dataset(Dataset):
    def __init__(self, txt_path, train_flag=True):
        self.imgs_info = self.get_images(txt_path)
        self.train_flag = train_flag
        
        self.train_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor(),
        ])
        
        self.val_tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        
    def get_images(self, txt_path):
        with open(DATA_PATH / txt_path, 'r', encoding='utf-8') as f:
            imgs_info = f.readlines()
            imgs_info = [x.strip().rsplit(maxsplit=1) for x in imgs_info if x.strip()]
        return imgs_info
    
    def padding_black(self, img):
        w, h = img.size
        scale = 224.0 / max(w, h)
        img_fg = img.resize([int(x) for x in [w * scale, h * scale]])
        
        size_fg = img_fg.size
        size_bg = (224, 224)
        img_bg = Image.new('RGB', size_bg)
        img_bg.paste(img_fg, ((size_bg[0] - size_fg[0]) // 2, (size_bg[1] - size_fg[1]) // 2))
        
        img = img_bg
        return img
    
    def __getitem__(self, index):
        img_path, label = self.imgs_info[index]
        img = Image.open(DATA_PATH / img_path).convert('RGB')
        img = self.padding_black(img)
        if self.train_flag: img = self.train_tf(img)
        else: img = self.val_tf(img)
        label = int(label)
        
        return img, label
    
    def __len__(self): return len(self.imgs_info)
    
if __name__ == '__main__':
    train_dataset = Garbage_Dataset(DATA_PATH / 'train.txt', train_flag=True)
    print(f"Train dataset length: {len(train_dataset)}")
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True)
    
    for image, label in tqdm(train_loader):
        print(f"Image shape: {image.shape}\nLabel: {label}")