import torch
import cv2
from torch.utils.data import Dataset
import random
from pathlib import Path

class ISBI_Loader(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.image_paths = list(Path(data_path).glob('image/*.png'))
        
    def augment(self, image, flipCode):
        return cv2.flip(image, flipCode)
    
    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label_path = str(image_path).replace('image', 'label')
        image, label = cv2.imread(str(image_path)), cv2.imread(label_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)
        flipCode = random.choice([-1, 0, 1, 2])
        if flipCode != 2:
            image = self.augment(image, flipCode)
            label = self.augment(label, flipCode)
        image = image.reshape(1, image.shape[0], image.shape[1])
        label = label.reshape(1, label.shape[0], label.shape[1])
        return image, label
    
    def __len__(self): return len(self.image_paths)
    
if __name__ == '__main__':
    isbi_dataset = ISBI_Loader(Path(__file__).parent / "data/train")
    print("数据个数：", len(isbi_dataset))
    train_loader = torch.utils.data.DataLoader(dataset=isbi_dataset, batch_size=2, shuffle=True)
    for image, label in train_loader:
        print(image.shape)