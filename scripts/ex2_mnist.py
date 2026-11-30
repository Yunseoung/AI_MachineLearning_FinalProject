import os
import glob
import re
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from PIL import Image
import matplotlib.pyplot as plt


# 1. Transform
transform = transforms.ToTensor()
# 2. Download MNIST
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# 3. Check data
print("Train data X:", train_dataset.data.shape)
print("Train data Y:", train_dataset.targets.shape)
# original data
print(train_dataset.data[0].shape)
print(train_dataset.targets[0].shape)

from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

# 1. Normalize Image Data (Add channel dimension (N, 1, 28, 28) for CNN compatibility)
X_train = (train_dataset.data.float() / 255.0).unsqueeze(1)
X_test = (test_dataset.data.float() / 255.0).unsqueeze(1)

# 2. One-hot Encoding
y_train = F.one_hot(train_dataset.targets, num_classes=10).float()
y_test = F.one_hot(test_dataset.targets, num_classes=10).float()

# 3. Create TensorDataset
train_data = TensorDataset(X_train, y_train)
test_data = TensorDataset(X_test, y_test)

# 4. Create DataLoader
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)

# 5. Check Batch
images, labels = next(iter(train_loader))

print(images.shape)  # (64, 28, 28)
print(labels.shape)  # (64, 10)

# # 4. Visualize
# plt.imshow(image.squeeze(), cmap="gray")
# plt.title(f"Label: {label}")
# plt.show()

# 6. Construct the MLP
# nn.Linear(28 * 28, 128) + nn.Tanh() : Perceptron layer
model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 512),
    nn.Tanh(),
    nn.Linear(512, 10),
    nn.Softmax(dim=1)
)

EPOCHS = 10
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

mlp_train_losses = []
mlp_val_losses = []
mlp_val_accuracies = []

print("\n========== [1] Training Original MLP Model ==========")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for images, labels in train_loader:

        # Forward propagation
        outputs = model(images)

        # Cross-Entropy between probabilities and One-hot labels
        loss = -torch.sum(
            labels * torch.log(outputs.clamp_min(1e-8)),
            dim=1
        ).mean()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)
    
    # -------------------------
    # Validation
    # -------------------------
    model.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            # Forward propagation
            outputs = model(images)

            # Cross-Entropy Loss
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            val_loss += loss.item()

            # Predicted and Ground-truth Labels
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total

    mlp_train_losses.append(train_loss)
    mlp_val_losses.append(val_loss)
    mlp_val_accuracies.append(val_accuracy)

    print(
        f"[Original MLP] Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )


# =========================================================
# 7. Task 1: Construct and Train Student Model (CNN + MLP)
# =========================================================
# Input shape: (Batch, 1, 28, 28)
# Conv1: (1, 28, 28) -> (16, 28, 28) -> MaxPool2d -> (16, 14, 14)
# Conv2: (16, 14, 14) -> (32, 14, 14) -> MaxPool2d -> (32, 7, 7)
# Flatten: 32 * 7 * 7 = 1568 -> Linear(1568, 128) -> Linear(128, 10)
model_student = nn.Sequential(
    nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(32 * 7 * 7, 128),
    nn.ReLU(),
    nn.Dropout(0.25),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)

optimizer_student = torch.optim.Adam(model_student.parameters(), lr=0.001)

student_train_losses = []
student_val_losses = []
student_val_accuracies = []

print("\n========== [2] Training Student CNN+MLP Model ==========")
for epoch in range(EPOCHS):
    model_student.train()
    total_loss = 0.0

    for images, labels in train_loader:

        # Forward propagation
        outputs = model_student(images)

        # Cross-Entropy between probabilities and One-hot labels
        loss = -torch.sum(
            labels * torch.log(outputs.clamp_min(1e-8)),
            dim=1
        ).mean()

        # Backpropagation
        optimizer_student.zero_grad()
        loss.backward()
        optimizer_student.step()

        total_loss += loss.item()
    train_loss = total_loss / len(train_loader)

    # -------------------------
    # Validation
    # -------------------------
    model_student.eval()

    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            # Forward propagation
            outputs = model_student(images)

            # Cross-Entropy Loss
            loss = -torch.sum(
                labels * torch.log(outputs.clamp_min(1e-8)),
                dim=1
            ).mean()

            val_loss += loss.item()

            # Predicted and Ground-truth Labels
            predicted = torch.argmax(outputs, dim=1)
            ground_truth = torch.argmax(labels, dim=1)

            correct += (predicted == ground_truth).sum().item()
            total += labels.size(0)

    val_loss /= len(test_loader)
    val_accuracy = 100 * correct / total

    student_train_losses.append(train_loss)
    student_val_losses.append(val_loss)
    student_val_accuracies.append(val_accuracy)

    print(
        f"[Student CNN+MLP] Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.2f}%"
    )


# =========================================================
# 8. Performance Comparison Summary (Original MLP vs Student)
# =========================================================
print("\n" + "=" * 75)
print(f"{'Epoch':^7} | {'MLP Train/Val Loss':^22} | {'MLP Acc':^9} || {'CNN+MLP Train/Val Loss':^22} | {'CNN+MLP Acc':^11}")
print("-" * 75)
for ep in range(EPOCHS):
    print(
        f"{ep+1:^7} | "
        f"{mlp_train_losses[ep]:.4f} / {mlp_val_losses[ep]:.4f}    | "
        f"{mlp_val_accuracies[ep]:>7.2f}% || "
        f"{student_train_losses[ep]:.4f} / {student_val_losses[ep]:.4f}    | "
        f"{student_val_accuracies[ep]:>9.2f}%"
    )
print("=" * 75)
print(f"Final Validation Accuracy -> Original MLP: {mlp_val_accuracies[-1]:.2f}% vs Student CNN+MLP: {student_val_accuracies[-1]:.2f}%")
print(f"Accuracy Improvement      -> +{student_val_accuracies[-1] - mlp_val_accuracies[-1]:.2f}%p")
print("=" * 75)


# -------------------------
# 9. Prediction Visualization (Original MLP vs Student CNN+MLP)
# -------------------------
model.eval()
model_student.eval()

test_images, labels = next(iter(test_loader))

with torch.no_grad():
    outputs_mlp = model(test_images)
    predicted_mlp = torch.argmax(outputs_mlp, dim=1)

    outputs_student = model_student(test_images)
    predicted_student = torch.argmax(outputs_student, dim=1)

    ground_truth = torch.argmax(labels, dim=1)

plt.figure(figsize=(15, 6))
plt.suptitle("Test Data Predictions (Original MLP vs. Student CNN+MLP)", fontsize=14)

for i in range(10):

    plt.subplot(2, 5, i + 1)

    plt.imshow(test_images[i].squeeze(), cmap="gray")

    is_student_correct = (predicted_student[i] == ground_truth[i])
    plt.title(
        f"CNN+MLP Pred: {predicted_student[i].item()} (MLP: {predicted_mlp[i].item()})\n"
        f"Actual: {ground_truth[i].item()}",
        color="green" if is_student_correct else "red",
        fontsize=10
    )

    plt.axis("off")

plt.tight_layout()
plt.show()


# =========================================================
# 10. Task 2: Recognize Real(Wild) Handwritten Digits
# =========================================================
def preprocess_handwritten_image(image_path):
    """
    Loads a user-drawn handwritten digit image (e.g., MS Paint white background,
    black ink, arbitrary resolution/margins) and preprocesses it to match MNIST:
      1. Grayscale conversion & intensity normalization to [0, 1]
      2. Color inversion (white background -> 0.0, black digit -> 1.0) & noise thresholding
      3. Tight bounding-box cropping around the digit
      4. Aspect-ratio preserving square padding & stroke dilation (for thin pen lines)
      5. Smooth downsampling to 20x20 + 4px border padding -> 28x28
      6. Center-of-mass alignment inside the 28x28 frame
    """
    raw_img = Image.open(image_path).convert("L")
    img_tensor = transforms.ToTensor()(raw_img).squeeze(0)  # (H, W) in [0.0, 1.0]

    # Invert if background is bright (white background -> 0, dark ink -> 1)
    if img_tensor.mean() > 0.5:
        img = 1.0 - img_tensor
    else:
        img = img_tensor.clone()

    # Remove faint background noise
    img = torch.where(img > 0.15, img, torch.zeros_like(img))

    # Tight bounding-box crop around foreground pixels
    fg_coords = torch.nonzero(img > 0.15, as_tuple=False)
    if fg_coords.numel() > 0:
        y_min = int(fg_coords[:, 0].min().item())
        y_max = int(fg_coords[:, 0].max().item())
        x_min = int(fg_coords[:, 1].min().item())
        x_max = int(fg_coords[:, 1].max().item())
        cropped = img[y_min : y_max + 1, x_min : x_max + 1]
    else:
        cropped = img

    # Pad shorter side symmetrically to form a square (S, S) preserving aspect ratio
    h, w = cropped.shape
    s = max(h, w)
    pad_top = (s - h) // 2
    pad_bottom = s - h - pad_top
    pad_left = (s - w) // 2
    pad_right = s - w - pad_left
    square = F.pad(cropped, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

    # Morphological dilation (via MaxPool2d) so thin Paint strokes match MNIST stroke thickness
    square_4d = square.unsqueeze(0).unsqueeze(0)  # (1, 1, S, S)
    dilation_kernel = max(3, int(round(s * 0.07)))
    if dilation_kernel % 2 == 0:
        dilation_kernel += 1
    dilated = F.max_pool2d(
        square_4d,
        kernel_size=dilation_kernel,
        stride=1,
        padding=dilation_kernel // 2
    )

    # Resize to 20x20 and normalize peak intensity to 1.0
    resized_20 = F.interpolate(dilated, size=(20, 20), mode="bilinear", align_corners=False)
    resized_20 = resized_20 / resized_20.max().clamp_min(1e-8)

    # Pad 4 pixels on each side -> (1, 1, 28, 28)
    mnist_28 = F.pad(resized_20, (4, 4, 4, 4), mode="constant", value=0.0).squeeze(0).squeeze(0)

    # Shift by Center of Mass to align with (13.5, 13.5) as in standard MNIST
    total_mass = mnist_28.sum().item()
    if total_mass > 1e-5:
        grid_y, grid_x = torch.meshgrid(
            torch.arange(28, dtype=torch.float32),
            torch.arange(28, dtype=torch.float32),
            indexing="ij"
        )
        cy = (mnist_28 * grid_y).sum().item() / total_mass
        cx = (mnist_28 * grid_x).sum().item() / total_mass
        shift_y = int(round(13.5 - cy))
        shift_x = int(round(13.5 - cx))
        shift_y = max(-3, min(3, shift_y))
        shift_x = max(-3, min(3, shift_x))

        padded_shift = F.pad(mnist_28, (4, 4, 4, 4), mode="constant", value=0.0)
        mnist_28 = padded_shift[4 - shift_y : 32 - shift_y, 4 - shift_x : 32 - shift_x]

    input_tensor = mnist_28.unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)
    return raw_img, mnist_28, input_tensor


def classify_and_visualize_wild_images(trained_model, baseline_model=None):
    """
    Finds handwritten digit PNG images in data/output, preprocesses and classifies them,
    prints the recognition results, and visualizes both raw and preprocessed images.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_dirs = [
        os.path.join(script_dir, "..", "data", "output"),
        os.path.join("./data", "output"),
        os.path.join("./final_project", "data", "output"),
    ]

    output_dir = None
    for d in candidate_dirs:
        if os.path.isdir(d):
            output_dir = os.path.abspath(d)
            break

    if output_dir is None:
        print("\n[Task 2] Could not find 'data/output' directory.")
        return

    image_paths = sorted(glob.glob(os.path.join(output_dir, "*.png")))
    if not image_paths:
        print(f"\n[Task 2] No PNG files found in: {output_dir}")
        return

    trained_model.eval()
    if baseline_model is not None:
        baseline_model.eval()

    print("\n========== [3] Task 2: Wild Handwritten Digit Recognition ==========")
    print(f"Loaded {len(image_paths)} handwritten image(s) from: {output_dir}")
    print("-" * 75)
    print(f"{'File Name':<15} | {'Actual':^8} | {'CNN+MLP Pred (Conf.)':^24} | {'Original MLP Pred':^18}")
    print("-" * 75)

    raw_images = []
    proc_images = []
    filenames = []
    actual_labels = []
    pred_labels = []
    pred_confs = []
    mlp_preds = []

    correct_student = 0
    correct_mlp = 0
    labeled_count = 0

    with torch.no_grad():
        for path in image_paths:
            fname = os.path.basename(path)
            raw_img, mnist_28, input_tensor = preprocess_handwritten_image(path)

            probs_student = trained_model(input_tensor)
            pred_student = int(torch.argmax(probs_student, dim=1).item())
            conf_student = float(probs_student[0, pred_student].item() * 100.0)

            if baseline_model is not None:
                probs_mlp = baseline_model(input_tensor)
                pred_mlp = int(torch.argmax(probs_mlp, dim=1).item())
            else:
                pred_mlp = -1

            # Extract ground-truth digit from filename (e.g., "number1.png" -> 1)
            match = re.search(r"(\d)", fname)
            actual = int(match.group(1)) if match else None

            if actual is not None:
                labeled_count += 1
                if pred_student == actual:
                    correct_student += 1
                if pred_mlp == actual:
                    correct_mlp += 1
                actual_str = str(actual)
            else:
                actual_str = "N/A"

            print(
                f"{fname:<15} | {actual_str:^8} | "
                f"{pred_student:^6} ({conf_student:>6.2f}%)       | "
                f"{pred_mlp if pred_mlp != -1 else 'N/A':^18}"
            )

            raw_images.append(raw_img)
            proc_images.append(mnist_28)
            filenames.append(fname)
            actual_labels.append(actual)
            pred_labels.append(pred_student)
            pred_confs.append(conf_student)
            mlp_preds.append(pred_mlp)

    print("-" * 75)
    if labeled_count > 0:
        print(
            f"Wild Handwritten Accuracy -> "
            f"Student CNN+MLP: {correct_student}/{labeled_count} ({100.0 * correct_student / labeled_count:.2f}%) | "
            f"Original MLP: {correct_mlp}/{labeled_count} ({100.0 * correct_mlp / labeled_count:.2f}%)"
        )
    print("=" * 75)

    # Visualize: Top row = Original User Image, Bottom row = Preprocessed (28x28) + Prediction
    num_imgs = len(image_paths)
    plt.figure(figsize=(max(15, num_imgs * 1.8), 5.5))
    plt.suptitle("Task 2: Wild Handwritten Digits - Original Input vs. Preprocessed (28x28) & Prediction", fontsize=14)

    for idx in range(num_imgs):
        # Row 1: Original Wild Image
        plt.subplot(2, num_imgs, idx + 1)
        plt.imshow(raw_images[idx], cmap="gray", vmin=0, vmax=255)
        plt.title(f"{filenames[idx]}\n(Original)", fontsize=9)
        plt.axis("off")

        # Row 2: Preprocessed 28x28 Image + Predicted Label
        plt.subplot(2, num_imgs, num_imgs + idx + 1)
        plt.imshow(proc_images[idx], cmap="gray", vmin=0.0, vmax=1.0)

        actual = actual_labels[idx]
        pred = pred_labels[idx]
        conf = pred_confs[idx]
        if actual is not None:
            is_correct = (pred == actual)
            title_color = "green" if is_correct else "red"
            title_text = f"Pred: {pred} ({conf:.1f}%)\nActual: {actual}"
        else:
            title_color = "blue"
            title_text = f"Pred: {pred} ({conf:.1f}%)"

        plt.title(title_text, color=title_color, fontsize=10, fontweight="bold")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


classify_and_visualize_wild_images(model_student, baseline_model=model)
