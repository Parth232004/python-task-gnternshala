import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from sklearn.model_selection import KFold
import numpy as np

# -----------------------------------------------------------
# MODEL: Minimal EfficientNet-style CNN
# -----------------------------------------------------------
class CBAMEfficientNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# -----------------------------------------------------------
# DATA PREPROCESS: CIFAR-10 Loaders
# -----------------------------------------------------------
def get_data_loaders(batch_size=32):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


# -----------------------------------------------------------
# TRAINING FUNCTION
# -----------------------------------------------------------
def train_model(model, train_loader, val_loader, epochs=5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    val_accuracies = []

    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        acc = 100 * correct / total
        val_accuracies.append(acc)
        print(f"Epoch [{epoch+1}/{epochs}] → Val Accuracy: {acc:.2f}%")

    return model, val_accuracies


# -----------------------------------------------------------
# CROSS-VALIDATION PIPELINE
# -----------------------------------------------------------
def cross_validate_model(k=5, epochs=5):
    train_loader, _ = get_data_loaders()
    train_dataset = train_loader.dataset

    # Convert dataset to tensors for index splitting
    data = [(img, label) for img, label in train_dataset]
    images, labels = zip(*data)
    images = torch.stack(images)
    labels = torch.tensor(labels)

    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    accuracies = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(images)):
        print(f"\n======== Fold {fold+1}/{k} ========")

        train_subset = torch.utils.data.Subset(train_dataset, train_idx)
        val_subset = torch.utils.data.Subset(train_dataset, val_idx)

        train_loader = torch.utils.data.DataLoader(train_subset, batch_size=32, shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_subset, batch_size=32, shuffle=False)

        model = CBAMEfficientNet(num_classes=10)
        _, acc = train_model(model, train_loader, val_loader, epochs=epochs)

        accuracies.append(acc[-1])

    print("\n======== CROSS-VALIDATION RESULTS ========")
    print("Accuracies:", accuracies)
    print(f"Mean Accuracy: {np.mean(accuracies):.2f}%")
    print(f"Std Dev: {np.std(accuracies):.2f}%")



# -----------------------------------------------------------
# RUN
# -----------------------------------------------------------
if __name__ == "__main__":
    cross_validate_model(k=5, epochs=5)
