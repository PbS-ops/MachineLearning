from dataset import Garbage_Dataset, DATA_PATH

from torch.utils.data import DataLoader
from torchvision import models
import torch.nn as nn
import torch.optim as optim
import torch
from tensorboardX import SummaryWriter

from loguru import logger
import time
from pathlib import Path
import shutil
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
DIR = Path(__file__).parent
LOGGER_DIR = DIR / "logs"
MODEL_DIR = DIR / "models"
LOGGER_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        batch_size = target.size(0)
        
        _, pred = output.topk(max(topk), 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        class_to = pred[0].cpu().numpy()
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res, class_to

def save_ckp(state, is_best, filename=MODEL_DIR / "checkpoint.pth.tar"):
    torch.save(state, filename)
    if is_best: shutil.copyfile(filename, MODEL_DIR / ('model_best_' + str(filename)))
    
def train(train_loader, model, criterion, optimizer, epoch, writer, logger):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.train()
    end = time.time()
    for i, (input, target) in tqdm(enumerate(train_loader), total=len(train_loader), position=1, leave=False):
        data_time.update(time.time() - end)
        
        input = input.to(device)
        target = target.to(device)
        
        output = model(input)
        loss = criterion(output, target)
        
        [prec1, prec5], class_to = accuracy(output, target, topk=(1, 5))
        losses.update(loss.item(), input.size(0))
        top1.update(prec1[0], input.size(0))
        top5.update(prec5[0], input.size(0))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        if i %10 == 0:
            logger.info(f"\n\nEpoch: [{epoch}][{i}/{len(train_loader)}]"
                        f"\n\nTime {batch_time.val:.3f} ({batch_time.avg:.3f})"
                        f"\n\nData {data_time.val:.3f} ({data_time.avg:.3f})"
                        f"\n\nLoss {losses.val:.4f} ({losses.avg:.4f})"
                        f"\n\nPrec@1 {top1.val:.3f} ({top1.avg:.3f})"
                        f"\n\nPrec@5 {top5.val:.3f} ({top5.avg:.3f})")
            
            writer.add_scalar('loss/train_loss', losses.val, global_step=epoch)
        
def validate(val_loader, model, criterion, epoch, writer, logger, phase='VAL'):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            input = input.to(device)
            target = target.to(device)
            # compute output
            output = model(input)
            loss = criterion(output, target)

            # measure accuracy and record loss
            [prec1, prec5], class_to = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(prec1[0], input.size(0))
            top5.update(prec5[0], input.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if i % 10 == 0:
                logger.info(f"\n\n{phase}: [{epoch}][{i}/{len(val_loader)}]"
                            f"\n\nTime {batch_time.val:.3f} ({batch_time.avg:.3f})"
                            f"\n\nLoss {losses.val:.4f} ({losses.avg:.4f})"
                            f"\n\nPrec@1 {top1.val:.3f} ({top1.avg:.3f})"
                            f"\n\nPrec@5 {top5.val:.3f} ({top5.avg:.3f})")
                
                writer.add_scalar('loss/val_loss', losses.val, global_step=epoch)
    return top1.avg, top5.avg

class AverageMeter:
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

if __name__ == '__main__':
    logger.remove()
    if not LOGGER_DIR.exists(): LOGGER_DIR.mkdir(parents=True, exist_ok=True)
    logger.add(LOGGER_DIR / f'train.log', rotation="10 MB")
    #-----------Step 1: Prepare dataset and dataloader----------------
    train_dir_list = DATA_PATH / 'train.txt'
    val_dir_list = DATA_PATH / 'val.txt'
    
    batch_size = 64
    epochs = 50
    num_classes = 214
    
    train_dataset = Garbage_Dataset(train_dir_list, train_flag=True)
    valid_dataset = Garbage_Dataset(val_dir_list, train_flag=False)
    train_loader = DataLoader(train_dataset, num_workers=8, pin_memory=True, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=valid_dataset, num_workers=8, pin_memory=True, batch_size=batch_size)
    
    train_dataset_len = len(train_dataset)
    valid_dataset_len = len(valid_dataset)
    logger.info(f"\n\nTrain dataset length: {train_dataset_len}\nValid dataset length: {valid_dataset_len}")
    
    #-----------Step 2: Prepare model, loss function, optimizer----------------
    model = models.resnet50(pretrained=True)
    fc_input_features = model.fc.in_features
    model.fc = nn.Linear(fc_input_features, num_classes)
    model = model.to(device)
    
    #-----------Step 3: Prepare loss function and optimizer----------------
    lr_init = 0.0001
    lr_stepsize = 20
    weight_decay = 0.001
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr_init, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=lr_stepsize, gamma=0.1)
    
    writer = SummaryWriter(DIR / 'runs' / 'resnet50')
    
    #----------Step 4: Start training and validation----------------
    best_prec1 = 0
    for epoch in tqdm(range(epochs), desc="Epochs", position=0, leave=True):
        train(train_loader, model, criterion, optimizer, epoch, writer, logger)
        scheduler.step()
        valid_prec1, valid_prec5 = validate(val_loader, model, criterion, epoch, writer, logger)
        save_ckp({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_prec1': best_prec1,
            'optimizer': optimizer.state_dict(),
        }, is_best=valid_prec1 > best_prec1, filename=MODEL_DIR / 'checkpoint_resnet50.pth.tar')
        best_prec1 = max(valid_prec1, best_prec1)
    writer.close()