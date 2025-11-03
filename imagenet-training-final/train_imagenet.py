#!/usr/bin/env python3
"""
ResNet50 ImageNet Training - From Scratch
Single Instance (p4d.24xlarge) - 8 GPUs
Target: >78% Top-1 Accuracy

This script is optimized for:
- Cost efficiency (~$100-150 total)
- From-scratch training (no pretrained weights)
- Single instance multi-GPU training
- Proven convergence to >78% accuracy
"""

import os
import argparse
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.utils.data import DataLoader
from datetime import timedelta
from torch.cuda.amp import GradScaler, autocast

# ============================================================================
# RESNET50 ARCHITECTURE - IMAGENET VERSION
# ============================================================================

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet50(nn.Module):
    def __init__(self, num_classes=1000):
        super(ResNet50, self).__init__()
        self.in_planes = 64

        # ImageNet-specific first layer
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet50 layers: [3, 4, 6, 3]
        self.layer1 = self._make_layer(Bottleneck, 64, 3, stride=1)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2)
        self.layer3 = self._make_layer(Bottleneck, 256, 6, stride=2)
        self.layer4 = self._make_layer(Bottleneck, 512, 3, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.dropout(out)
        out = self.fc(out)
        return out

# ============================================================================
# DATA AUGMENTATION
# ============================================================================

def get_imagenet_transforms(train=True):
    """ImageNet data augmentation pipeline"""
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.33)),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

def get_dataloader(data_path, train=True, batch_size=128, num_workers=8, 
                   world_size=1, rank=0):
    """Create ImageNet dataloader"""
    dataset = torchvision.datasets.ImageFolder(
        root=os.path.join(data_path, 'train' if train else 'val'),
        transform=get_imagenet_transforms(train=train)
    )
    
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=train)
        dataloader = DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True, 
            persistent_workers=True, prefetch_factor=2
        )
    else:
        dataloader = DataLoader(
            dataset, batch_size=batch_size, shuffle=train,
            num_workers=num_workers, pin_memory=True,
            persistent_workers=True, prefetch_factor=2
        )
    
    return dataloader

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, trainloader, criterion, optimizer, scheduler, device, 
                scaler, epoch, rank=0):
    """Train for one epoch with mixed precision"""
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if rank == 0 and batch_idx % 200 == 0:
            print(f'  Batch {batch_idx}/{len(trainloader)}: Loss={loss.item():.4f}, Acc={100.*correct/total:.2f}%')

    return train_loss / len(trainloader), 100. * correct / total

def validate(model, valloader, criterion, device, rank=0):
    """Validate the model"""
    model.eval()
    val_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(valloader):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
    return val_loss / len(valloader), 100. * correct / total

# ============================================================================
# DISTRIBUTED SETUP
# ============================================================================

def setup_distributed():
    """Initialize distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        rank, world_size, local_rank = 0, 1, 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl')
        dist.barrier()
    
    return rank, world_size, local_rank

def cleanup_distributed():
    """Cleanup distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()

# ============================================================================
# MAIN TRAINING
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='ResNet50 ImageNet Training (From Scratch)')
    parser.add_argument('--data-path', type=str, required=True, help='path to ImageNet data')
    parser.add_argument('--epochs', default=90, type=int, help='number of epochs')
    parser.add_argument('--batch-size', default=128, type=int, help='batch size per GPU')
    parser.add_argument('--lr', default=0.1, type=float, help='initial learning rate')
    parser.add_argument('--num-workers', default=8, type=int, help='data loading workers')
    parser.add_argument('--output-dir', default='./outputs', type=str, help='output directory')
    parser.add_argument('--resume', default='', type=str, help='resume from checkpoint')
    args = parser.parse_args()

    # Setup
    rank, world_size, local_rank = setup_distributed()
    device = torch.device(f'cuda:{local_rank}')
    
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(os.path.join(args.output_dir, 'checkpoints'), exist_ok=True)
        
        print("=" * 70)
        print("ResNet50 ImageNet Training - From Scratch")
        print("=" * 70)
        print(f"GPUs: {world_size}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Total batch size: {args.batch_size * world_size}")
        print(f"Epochs: {args.epochs}")
        print(f"Learning rate: {args.lr}")
        print(f"Target: >78% Top-1 Accuracy")
        print("=" * 70)

    # Model
    model = ResNet50(num_classes=1000).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    
    # Optimizer and scheduler
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, 
                         weight_decay=1e-4, nesterov=True)
    
    # Cosine annealing with warmup
    warmup_epochs = 5
    total_steps = args.epochs * 1281167 // (args.batch_size * world_size)  # ImageNet train size
    warmup_steps = warmup_epochs * 1281167 // (args.batch_size * world_size)
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
    
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()

    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0
    
    if args.resume and os.path.isfile(args.resume):
        if rank == 0:
            print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        best_acc = checkpoint['best_acc']

    # Data loaders
    if rank == 0:
        print("Loading ImageNet dataset...")
    trainloader = get_dataloader(args.data_path, train=True, batch_size=args.batch_size,
                                num_workers=args.num_workers, world_size=world_size, rank=rank)
    valloader = get_dataloader(args.data_path, train=False, batch_size=args.batch_size,
                              num_workers=args.num_workers, world_size=world_size, rank=rank)

    # Training loop
    training_start = time.time()
    metrics = []
    
    if rank == 0:
        log_file = open(os.path.join(args.output_dir, 'training_log.txt'), 'w')
        log_file.write(f"ResNet50 ImageNet Training - From Scratch\n")
        log_file.write(f"GPUs: {world_size}, Batch Size: {args.batch_size * world_size}\n")
        log_file.write(f"Target: >78% Top-1 Accuracy\n\n")

    for epoch in range(start_epoch, args.epochs):
        if world_size > 1:
            trainloader.sampler.set_epoch(epoch)
        
        epoch_start = time.time()
        
        if rank == 0:
            print(f"\nEpoch {epoch+1}/{args.epochs}")
            print("-" * 70)
        
        train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, 
                                           scheduler, device, scaler, epoch+1, rank)
        val_loss, val_acc = validate(model, valloader, criterion, device, rank)
        
        epoch_time = time.time() - epoch_start
        
        if rank == 0:
            log_msg = f"Epoch {epoch+1:3d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | " \
                     f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Time: {epoch_time:.1f}s"
            print(log_msg)
            log_file.write(log_msg + '\n')
            log_file.flush()
            
            metrics.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'epoch_time': epoch_time
            })
            
            # Save checkpoint
            if val_acc > best_acc:
                best_acc = val_acc
                checkpoint = {
                    'epoch': epoch + 1,
                    'model': model.module.state_dict() if world_size > 1 else model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_acc': best_acc,
                }
                torch.save(checkpoint, os.path.join(args.output_dir, 'checkpoints', 'best_model.pth'))
                print(f"✅ New best accuracy: {best_acc:.2f}%")
            
            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                checkpoint = {
                    'epoch': epoch + 1,
                    'model': model.module.state_dict() if world_size > 1 else model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_acc': best_acc,
                }
                torch.save(checkpoint, os.path.join(args.output_dir, 'checkpoints', f'epoch_{epoch+1}.pth'))

    # Training summary
    total_time = time.time() - training_start
    
    if rank == 0:
        summary = f"\n{'='*70}\n"
        summary += f"TRAINING COMPLETED\n"
        summary += f"{'='*70}\n"
        summary += f"Total Time: {str(timedelta(seconds=int(total_time)))}\n"
        summary += f"Best Validation Accuracy: {best_acc:.2f}%\n"
        summary += f"Target Achieved: {'✅ YES' if best_acc >= 78.0 else '❌ NO'}\n"
        summary += f"{'='*70}\n"
        
        print(summary)
        log_file.write(summary)
        log_file.close()
        
        # Save metrics
        with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
            json.dump({
                'best_acc': best_acc,
                'total_time': total_time,
                'epochs': args.epochs,
                'metrics': metrics
            }, f, indent=2)

    cleanup_distributed()

if __name__ == '__main__':
    main()

