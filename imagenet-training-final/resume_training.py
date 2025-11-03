#!/usr/bin/env python3
"""
Resume ImageNet Training from Epoch 90
Restarts LR with small value and continues training
"""
import os, argparse, time, torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision, torchvision.transforms as transforms
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.utils.data import DataLoader
from datetime import timedelta
from torch.amp import GradScaler, autocast
from PIL import Image, ImageFile

# Allow loading of truncated/corrupted images
ImageFile.LOAD_TRUNCATED_IMAGES = True

class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, 1, stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes))
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x))

class ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(Bottleneck, 64, 3, 1)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, 2)
        self.layer3 = self._make_layer(Bottleneck, 256, 6, 2)
        self.layer4 = self._make_layer(Bottleneck, 512, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * 4, num_classes)
    def _make_layer(self, block, planes, num_blocks, stride):
        layers = []
        for s in [stride] + [1]*(num_blocks-1):
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.avgpool(self.layer4(self.layer3(self.layer2(self.layer1(out)))))
        return self.fc(torch.flatten(out, 1))

def robust_image_loader(path):
    """Load image with error handling for corrupted files"""
    try:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    except Exception as e:
        return Image.new('RGB', (224, 224), (0, 0, 0))

class RobustImageFolder(torchvision.datasets.ImageFolder):
    """ImageFolder that uses robust_image_loader"""
    def __init__(self, root, transform=None):
        super().__init__(root, transform=transform, loader=robust_image_loader)

def get_transforms(train):
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5)])
    return transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

def custom_collate_fn(batch, num_classes=1000):
    """Custom collate_fn to ensure labels are within bounds"""
    images = []
    labels = []
    for img, label in batch:
        images.append(img)
        labels.append(torch.clamp(torch.tensor(label), 0, num_classes - 1))
    return torch.stack(images), torch.stack(labels)

def get_loader(data_path, train, batch_size, num_workers, world_size, rank, num_classes=1000):
    dataset = RobustImageFolder(
        root=os.path.join(data_path, 'train' if train else 'val'),
        transform=get_transforms(train))
    
    sampler = DistributedSampler(dataset, world_size, rank, shuffle=train) if world_size > 1 else None
    
    collate_fn_with_classes = lambda batch: custom_collate_fn(batch, num_classes)

    return DataLoader(dataset, batch_size, sampler=sampler, shuffle=(train and not sampler),
                     num_workers=num_workers, pin_memory=True, persistent_workers=True, prefetch_factor=2,
                     collate_fn=collate_fn_with_classes)

def train_epoch(model, loader, criterion, optimizer, device, scaler, rank):
    model.train()
    loss_sum, correct, total = 0, 0, 0
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        optimizer.zero_grad()
        with autocast('cuda'):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss_sum += loss.item()
        correct += outputs.max(1)[1].eq(targets).sum().item()
        total += targets.size(0)
        if rank == 0 and batch_idx % 200 == 0:
            print(f'  Batch {batch_idx}: Loss={loss.item():.4f}, Acc={100.*correct/total:.2f}%')
    return loss_sum / len(loader), 100. * correct / total

def validate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0, 0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            with autocast('cuda'):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            loss_sum += loss.item()
            correct += outputs.max(1)[1].eq(targets).sum().item()
            total += targets.size(0)
    return loss_sum / len(loader), 100. * correct / total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--resume', required=True, help='Path to checkpoint to resume from')
    parser.add_argument('--additional-epochs', default=25, type=int, help='Number of additional epochs')
    parser.add_argument('--batch-size', default=128, type=int)
    parser.add_argument('--restart-lr', default=0.001, type=float, help='Restart learning rate')
    parser.add_argument('--num-workers', default=8, type=int)
    parser.add_argument('--output-dir', default='./outputs_resumed')
    args = parser.parse_args()
    
    if 'RANK' in os.environ:
        rank, world_size, local_rank = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
    else:
        rank, world_size, local_rank = 0, 1, 0
    
    device = torch.device(f'cuda:{local_rank}')
    
    if rank == 0:
        os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
        print(f"="*70)
        print(f"RESUMED IMAGENET TRAINING")
        print(f"="*70)
        print(f"Resuming from: {args.resume}")
        print(f"GPUs={world_size}, Batch={args.batch_size * world_size}")
        print(f"Additional Epochs={args.additional_epochs}")
        print(f"Restart LR={args.restart_lr}")
        print(f"Target: Push from 76.75% to >78%")
        print(f"="*70)
    
    model = ResNet50(num_classes=1000).to(device)
    
    # Load checkpoint
    if rank == 0:
        print(f"Loading checkpoint: {args.resume}")
    ckpt = torch.load(args.resume, map_location=device)
    model.load_state_dict(ckpt['model'])
    start_epoch = ckpt.get('epoch', 90)
    best_acc = ckpt.get('acc', 0)
    
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    
    if rank == 0:
        print(f"Loaded model from epoch {start_epoch} with accuracy {best_acc:.2f}%")
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
        print("Loading ImageNet dataset...")
    
    trainloader = get_loader(args.data_path, True, args.batch_size, args.num_workers, world_size, rank, num_classes=1000)
    valloader = get_loader(args.data_path, False, args.batch_size, args.num_workers, world_size, rank, num_classes=1000)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=args.restart_lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    
    # Cosine annealing for additional epochs
    def lr_lambda(epoch):
        progress = epoch / args.additional_epochs
        return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler('cuda')
    
    training_start = time.time()
    if rank == 0:
        log = open(os.path.join(args.output_dir, 'resumed_training_log.txt'), 'w')
        log.write(f"Resumed ImageNet Training\n")
        log.write(f"Starting from epoch {start_epoch} with {best_acc:.2f}%\n")
        log.write(f"Restart LR={args.restart_lr}, Additional Epochs={args.additional_epochs}\n\n")
    
    for epoch in range(args.additional_epochs):
        if world_size > 1:
            trainloader.sampler.set_epoch(start_epoch + epoch)
        
        current_lr = optimizer.param_groups[0]['lr']
        epoch_start = time.time()
        
        actual_epoch = start_epoch + epoch + 1
        
        if rank == 0:
            print(f"\nEpoch {actual_epoch} (Resume +{epoch+1}/{args.additional_epochs}) | LR: {current_lr:.6f}")
            print("-"*70)
        
        train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device, scaler, rank)
        val_loss, val_acc = validate(model, valloader, criterion, device)
        
        scheduler.step()
        
        epoch_time = time.time() - epoch_start
        
        if rank == 0:
            msg = f"Epoch {actual_epoch:3d} | LR: {current_lr:.6f} | TrL: {train_loss:.4f} | TrA: {train_acc:.2f}% | VL: {val_loss:.4f} | VA: {val_acc:.2f}% | Time: {epoch_time:.1f}s"
            print(msg)
            log.write(msg + '\n')
            log.flush()
            
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'model': model.module.state_dict() if world_size > 1 else model.state_dict(),
                    'acc': best_acc,
                    'epoch': actual_epoch,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict()
                }, os.path.join(args.output_dir, 'checkpoints', 'best_model_resumed.pth'))
                print(f"✅ Best: {best_acc:.2f}%")
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                torch.save({
                    'model': model.module.state_dict() if world_size > 1 else model.state_dict(),
                    'acc': val_acc,
                    'epoch': actual_epoch,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict()
                }, os.path.join(args.output_dir, 'checkpoints', f'epoch_{actual_epoch}.pth'))
    
    if rank == 0:
        total_time = time.time() - training_start
        summary = f"\n{'='*70}\nRESUMED TRAINING COMPLETED | Time: {timedelta(seconds=int(total_time))} | Best: {best_acc:.2f}%\n"
        summary += f"Improvement: {best_acc - ckpt.get('acc', 0):.2f}%\n"
        summary += f"Target: >78% | Result: {'✅ ACHIEVED!' if best_acc >= 78.0 else f'Got {best_acc:.2f}%'}\n{'='*70}\n"
        print(summary)
        log.write(summary)
        log.close()
    
    if dist.is_initialized():
        dist.destroy_process_group()

if __name__ == '__main__':
    main()

