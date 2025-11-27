import os
import cv2
import torch
import random
import numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
LANE_DIR = "data/patches/lane/"
NOT_DIR = "data/patches/not_lane/"
MODEL_OUT = "lane_classifier.pth"

PATCH_SIZE = 16
BATCH_SIZE = 256
EPOCHS = 8
LR = 1e-3

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", DEVICE)


# ---------------------------------------------------------------------
# DATASET CLASS
# ---------------------------------------------------------------------
class LaneDataset(Dataset):
    def __init__(self, lane_dir, not_dir):
        self.samples = []

        lane_files = [os.path.join(lane_dir, f) for f in os.listdir(lane_dir)]
        not_files = [os.path.join(not_dir, f) for f in os.listdir(not_dir)]

        print(f"Loading {len(lane_files)} lane patches")
        print(f"Loading {len(not_files)} not-lane patches")

        # Add (path, label)
        for p in lane_files:
            self.samples.append((p, 1))
        for p in not_files:
            self.samples.append((p, 0))

        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            img = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.uint8)

        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, 0)

        return (
            torch.tensor(img, dtype=torch.float32),
            torch.tensor(label, dtype=torch.float32),
        )


# ---------------------------------------------------------------------
# MICRO CNN MODEL
# ---------------------------------------------------------------------
class MicroLaneCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),

            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(16 * PATCH_SIZE * PATCH_SIZE, 32),
            nn.ReLU(),

            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------
# MAIN (Windows-safe)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    # IMPORTANT: Windows cannot use multiprocessing without this guard!
    train_loader = DataLoader(
        LaneDataset(LANE_DIR, NOT_DIR),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,    # Windows safe
        drop_last=True
    )

    model = MicroLaneCNN().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print("\nStarting training...\n")

    try:
        for epoch in range(EPOCHS):
            running_loss = 0.0
            correct = 0
            total = 0

            for imgs, labels in train_loader:
                imgs = imgs.to(DEVICE)
                labels = labels.to(DEVICE).unsqueeze(1)

                preds = model(imgs)
                loss = criterion(preds, labels)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * imgs.size(0)

                predicted = (preds > 0.5).float()
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

            print(
                f"Epoch [{epoch+1}/{EPOCHS}] "
                f"Loss: {running_loss/total:.4f} "
                f"Acc: {100*(correct/total):.2f}%"
            )

    except KeyboardInterrupt:
        print("\n❗ Training interrupted by user.")

    print("\nSaving model...")
    torch.save(model.state_dict(), MODEL_OUT)
    print(f"Model saved as {MODEL_OUT}")
