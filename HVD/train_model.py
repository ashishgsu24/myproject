# train_model.py
import json
import os

import cv2
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

# ==============================
# 1. Category Mapping
# ==============================
COCO_TO_MODEL = {
    1: 1,  # person
    2: 2,  # car
    3: 2,  # motorcycle
    4: 2,  # bicycle
    5: 2,  # bus
    6: 2,  # truck
    7: 2,  # train
}

# ==============================
# 2. Custom Dataset
# ==============================
class CocoDataset(Dataset):
    def __init__(self, images_dir, annotations_path, transforms=None):
        self.images_dir = images_dir
        self.transforms = transforms

        with open(annotations_path) as f:
            coco = json.load(f)

        self.images = {img['id']: img['file_name'] for img in coco['images']}
        self.annotations = {}
        for ann in coco['annotations']:
            img_id = ann['image_id']
            self.annotations.setdefault(img_id, []).append(ann)
        self.image_ids = list(self.images.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.images_dir, self.images[img_id])
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        annots = self.annotations.get(img_id, [])
        boxes, labels = [], []
        for obj in annots:
            x, y, w, h = obj['bbox']
            cat_id = obj['category_id']
            if cat_id in COCO_TO_MODEL:
                boxes.append([x, y, x + w, y + h])
                labels.append(COCO_TO_MODEL[cat_id])

        if len(boxes) == 0:
            return None

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}
        if self.transforms:
            image = self.transforms(image)
        return image, target

def transform(img):
    return F.to_tensor(img)

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return tuple(zip(*batch))

# ==============================
# 3. Load Data
# ==============================
train_dataset = CocoDataset(
    images_dir=r"C:\Users\yache\Downloads\Human and vehicle detection.v2i.coco\train",
    annotations_path=r"C:\Users\yache\Downloads\Human and vehicle detection.v2i.coco\train\_annotations.coco.json",
    transforms=transform
)
train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

# ==============================
# 4. Model Setup
# ==============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)  # background + person + vehicle
model.to(device)

optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)

# ==============================
# 5. Training Loop
# ==============================
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for images, targets in train_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())
        optimizer.zero_grad()
        losses.backward()
        optimizer.step()
        total_loss += losses.item()
    print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "fasterrcnn_human_vehicle.pth")
print("✅ Model saved as fasterrcnn_human_vehicle.pth")
