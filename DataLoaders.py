import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, utils

#Balanced Skin Cancer MNIST:HAM 10000 Dataset
class Ham10000Dataset(Dataset):

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

    # Get all subdirectories (each is a class)
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        # Collect all image paths and their labels
        self.samples = []
        for cls_name in self.classes:
            cls_folder = os.path.join(root_dir, cls_name)
            for filename in os.listdir(cls_folder):
                file_path = os.path.join(cls_folder, filename)
                self.samples.append((file_path, self.class_to_idx[cls_name]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, label


#Transformers
train_transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.CenterCrop(224),
    transforms.RandomHorizontalFlip(p=0.5),   
    transforms.RandomVerticalFlip(p=0.5),   
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                     std=[0.229, 0.224, 0.225])

])

#dateset  
training_data = Ham10000Dataset(
    root_dir="data/base_dir/train_dir",
    transform=train_transform
)

validation_data = Ham10000Dataset(
    root_dir="data/base_dir/val_dir",
    transform=train_transform
)


#data loaders
# Dataloaders
train_dataloader = DataLoader(
    training_data,
    batch_size=16,
    shuffle=True,)

validation_dataloader = DataLoader(
    validation_data,
    batch_size=16,
    shuffle=True,)