from unet_model import UNet
from dataset import ISBI_Loader
from torch import optim
import torch.nn as nn
import torch
from pathlib import Path
from tqdm import tqdm
from loguru import logger

def train_net(net, datapath, device, epochs=40, batch_size=1, lr=1e-5):
    isbi_dataset = ISBI_Loader(datapath)
    train_loader = torch.utils.data.DataLoader(dataset=isbi_dataset, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(net.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    best_loss = float('inf')
    for epoch in tqdm(range(epochs), desc="Training"):
        net.train()  # train mode
        for image, label in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            optimizer.zero_grad()  ####
            image, label = image.to(device=device, dtype=torch.float32), label.to(device=device, dtype=torch.float32)
            pred = net(image)
            loss = criterion(pred, label)  ###
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")
            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save(net.state_dict(), Path(__file__).parent / "best_model.pth")
            loss.backward()  ###
            optimizer.step()  ####
            
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = UNet(n_channels=1, n_classes=1).to(device=device)
    train_net(net, datapath=Path(__file__).parent / "data/train", device=device, epochs=40, batch_size=2, lr=1e-5)