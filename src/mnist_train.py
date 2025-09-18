"""
MNIST Handwritten Digit Recognition - AI Introduction for High School Students

This script demonstrates how to train and test a neural network to recognize handwritten digits.
The MNIST dataset contains 70,000 images of handwritten digits commonly used for ML education.

Author: AI Teaching Assistant
Date: 2024
"""

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms


class NeuralNetwork(nn.Module):
    """
    A simple neural network for digit classification.

    Architecture:
    - Input layer: 784 neurons (28x28 pixel image flattened)
    - Hidden layer 1: 128 neurons with ReLU activation
    - Hidden layer 2: 64 neurons with ReLU activation
    - Output layer: 10 neurons (one for each digit 0-9)
    """

    def __init__(self):
        super().__init__()

        # Define the layers of our neural network
        # nn.Linear creates a fully connected layer
        self.flatten = nn.Flatten()  # Converts 28x28 image to 784-element vector
        self.layer1 = nn.Linear(784, 128)  # Input layer to first hidden layer
        self.layer2 = nn.Linear(128, 64)  # First hidden layer to second hidden layer
        self.layer3 = nn.Linear(64, 10)  # Second hidden layer to output layer

        # ReLU (Rectified Linear Unit) is an activation function
        # It outputs max(0, x), which helps the network learn non-linear patterns
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: how data flows through the network

        Args:
            x: Input tensor containing batch of images

        Returns:
            Output tensor with predictions for each digit class
        """
        # Step 1: Flatten the 28x28 image into a 784-element vector
        x = self.flatten(x)

        # Step 2: Pass through first layer and apply ReLU activation
        x = self.relu(self.layer1(x))

        # Step 3: Pass through second layer and apply ReLU activation
        x = self.relu(self.layer2(x))

        # Step 4: Pass through output layer (no activation - raw scores)
        x = self.layer3(x)

        return x


def load_mnist_data(
    batch_size: int = 64,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Load and prepare the MNIST dataset for training and testing.

    Args:
        batch_size: Number of images to process at once

    Returns:
        Tuple of (train_loader, test_loader)
    """
    print("📦 Loading MNIST dataset...")

    # Transform to convert images to tensors and normalize pixel values
    # Normalization helps the network learn faster and more stably
    transform = transforms.Compose(
        [
            transforms.ToTensor(),  # Convert PIL image to tensor
            transforms.Normalize((0.1307,), (0.3081,)),  # Normalize with MNIST mean and std
        ]
    )

    # Download and load training data
    train_dataset = torchvision.datasets.MNIST(
        root="./data",  # Where to save the data
        train=True,  # We want the training set
        download=True,  # Download if not already present
        transform=transform,  # Apply our transformations
    )

    # Download and load test data
    test_dataset = torchvision.datasets.MNIST(
        root="./data", train=False, download=True, transform=transform  # We want the test set
    )

    # Create data loaders to efficiently batch and shuffle data
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # Shuffle training data for better learning
        num_workers=2,  # Use multiple processes for faster loading
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2  # Don't shuffle test data
    )

    print("✅ Dataset loaded successfully!")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Test samples: {len(test_dataset)}")

    return train_loader, test_loader


def visualize_sample_data(data_loader: torch.utils.data.DataLoader, num_samples: int = 8) -> None:
    """
    Display sample images from the dataset to understand what we're working with.

    Args:
        data_loader: DataLoader containing the images
        num_samples: Number of sample images to display
    """
    print("🖼️  Displaying sample images...")

    # Get a batch of data
    data_iter = iter(data_loader)
    images, labels = next(data_iter)

    # Create a figure with subplots
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    fig.suptitle("Sample MNIST Handwritten Digits", fontsize=16)

    for i in range(num_samples):
        row = i // 4
        col = i % 4

        # Convert tensor to numpy and remove the channel dimension
        img = images[i].squeeze().numpy()

        # Display the image
        axes[row, col].imshow(img, cmap="gray")
        axes[row, col].set_title(f"Label: {labels[i].item()}")
        axes[row, col].axis("off")  # Remove axis ticks

    plt.tight_layout()
    plt.show()


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    num_epochs: int = 5,
    learning_rate: float = 0.001,
) -> list[float]:
    """
    Train the neural network on the MNIST dataset.

    Args:
        model: The neural network to train
        train_loader: DataLoader with training data
        num_epochs: Number of times to go through the entire dataset
        learning_rate: How fast the model learns (step size for updates)

    Returns:
        List of training losses for each epoch
    """
    print(f"🎯 Starting training for {num_epochs} epochs...")

    # Define loss function and optimizer
    # CrossEntropyLoss is perfect for classification problems
    criterion = nn.CrossEntropyLoss()

    # Adam optimizer is a popular choice - it adapts the learning rate automatically
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Keep track of losses for plotting
    epoch_losses = []

    # Training loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0

        # Process each batch of data
        for batch_idx, (data, targets) in enumerate(train_loader):
            # Zero the gradients (important!)
            optimizer.zero_grad()

            # Forward pass: compute predictions
            outputs = model(data)

            # Compute loss (how wrong are our predictions?)
            loss = criterion(outputs, targets)

            # Backward pass: compute gradients
            loss.backward()

            # Update model parameters
            optimizer.step()

            # Keep track of statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += targets.size(0)
            correct_predictions += (predicted == targets).sum().item()

            # Print progress every 100 batches
            if batch_idx % 100 == 0:
                print(
                    f"   Epoch {epoch + 1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}"
                )

        # Calculate average loss and accuracy for this epoch
        avg_loss = running_loss / len(train_loader)
        accuracy = 100 * correct_predictions / total_samples
        epoch_losses.append(avg_loss)

        print(f"📊 Epoch {epoch + 1}/{num_epochs} completed:")
        print(f"   Average Loss: {avg_loss:.4f}")
        print(f"   Training Accuracy: {accuracy:.2f}%")
        print()

    print("🎉 Training completed!")
    return epoch_losses


def test_model(model: nn.Module, test_loader: torch.utils.data.DataLoader) -> float:
    """
    Evaluate the trained model on test data to see how well it generalizes.

    Args:
        model: The trained neural network
        test_loader: DataLoader with test data

    Returns:
        Test accuracy as a percentage
    """
    print("🧪 Testing model on unseen data...")

    model.eval()  # Set model to evaluation mode (disables dropout, etc.)
    correct = 0
    total = 0

    # We don't need gradients for testing, so we can save memory
    with torch.no_grad():
        for data, targets in test_loader:
            # Get model predictions
            outputs = model(data)

            # Get the predicted class (highest score)
            _, predicted = torch.max(outputs, 1)

            # Count correct predictions
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

    # Calculate accuracy
    accuracy = 100 * correct / total
    print(f"🎯 Test Accuracy: {accuracy:.2f}% ({correct}/{total})")

    return accuracy


def visualize_predictions(
    model: nn.Module, test_loader: torch.utils.data.DataLoader, num_samples: int = 8
) -> None:
    """
    Show some test images along with the model's predictions.

    Args:
        model: The trained neural network
        test_loader: DataLoader with test data
        num_samples: Number of samples to display
    """
    print("🔍 Visualizing model predictions...")

    model.eval()

    # Get a batch of test data
    data_iter = iter(test_loader)
    images, labels = next(data_iter)

    # Get predictions
    with torch.no_grad():
        outputs = model(images)
        _, predictions = torch.max(outputs, 1)

    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle("Model Predictions vs True Labels", fontsize=16)

    for i in range(num_samples):
        row = i // 4
        col = i % 4

        # Convert tensor to numpy
        img = images[i].squeeze().numpy()

        # Display image
        axes[row, col].imshow(img, cmap="gray")

        # Create title with prediction and true label
        pred = predictions[i].item()
        true = labels[i].item()

        # Color the title based on correctness
        color = "green" if pred == true else "red"
        axes[row, col].set_title(f"Pred: {pred}, True: {true}", color=color)
        axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()


def plot_training_progress(losses: list[float]) -> None:
    """
    Plot the training loss over epochs to visualize learning progress.

    Args:
        losses: List of training losses for each epoch
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(losses) + 1), losses, "b-", linewidth=2, marker="o")
    plt.title("Training Loss Over Time", fontsize=16)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main() -> None:
    """
    Main function that orchestrates the entire machine learning pipeline.
    """
    print("🚀 Welcome to MNIST Digit Recognition!")
    print("=" * 50)

    # Set random seed for reproducible results
    torch.manual_seed(42)

    # Step 1: Load and prepare data
    train_loader, test_loader = load_mnist_data(batch_size=64)

    # Step 2: Visualize some sample data
    visualize_sample_data(train_loader)

    # Step 3: Create our neural network model
    print("🧠 Creating neural network...")
    model = NeuralNetwork()

    # Print model architecture
    print("📋 Model Architecture:")
    print(model)
    print()

    # Count total parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"🔢 Total parameters: {total_params:,}")
    print()

    # Step 4: Train the model
    training_losses = train_model(model, train_loader, num_epochs=5, learning_rate=0.001)

    # Step 5: Test the model
    test_accuracy = test_model(model, test_loader)

    # Step 6: Visualize results
    plot_training_progress(training_losses)
    visualize_predictions(model, test_loader)

    # Step 7: Save the trained model
    torch.save(model.state_dict(), "mnist_model.pth")
    print("💾 Model saved as 'mnist_model.pth'")

    print("\n🎉 Congratulations! You've successfully trained an AI model!")
    print("   Your model can now recognize handwritten digits!")
    print(f"Final test accuracy: {test_accuracy:.2f}%")


if __name__ == "__main__":
    main()
