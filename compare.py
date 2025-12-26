import torch
from efficientnet_pytorch import EfficientNet
from model import CBAMEfficientNet
from preprocess import get_data_loaders
from train import train_model
import matplotlib.pyplot as plt

def compare_models():
    train_loader, test_loader = get_data_loaders()

    # Baseline EfficientNet
    baseline_model = EfficientNet.from_pretrained('efficientnet-b0', num_classes=10)
    print("Training Baseline EfficientNet...")
    baseline_losses, baseline_accuracies = train_model(baseline_model, train_loader, test_loader, epochs=5)

    # Proposed CBAM-EfficientNet
    proposed_model = CBAMEfficientNet(num_classes=10)
    print("Training CBAM-EfficientNet...")
    proposed_losses, proposed_accuracies = train_model(proposed_model, train_loader, test_loader, epochs=5)

    # Plot comparison
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(baseline_losses, label='Baseline')
    plt.plot(proposed_losses, label='CBAM-EfficientNet')
    plt.title('Training Loss Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(baseline_accuracies, label='Baseline')
    plt.plot(proposed_accuracies, label='CBAM-EfficientNet')
    plt.title('Test Accuracy Comparison')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.savefig('comparison.png')
    plt.show()

    print(f"Final Baseline Accuracy: {baseline_accuracies[-1]:.2f}%")
    print(f"Final CBAM-EfficientNet Accuracy: {proposed_accuracies[-1]:.2f}%")

if __name__ == "__main__":
    compare_models()