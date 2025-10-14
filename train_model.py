import os
import sys
import django
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
import numpy as np
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from datetime import datetime

# Setup Django
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'digit_recognition_project.settings')
django.setup()

from digit_app.models import DigitSample, ModelTraining


class ImprovedDigitCNN(nn.Module):
    """Improved CNN model with better architecture for 64x64 images."""
    def __init__(self, input_size=64, dropout_rate=0.3):
        super(ImprovedDigitCNN, self).__init__()
        self.input_size = input_size
        
        # Convolutional layers with batch normalization
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(dropout_rate)
        
        # Calculate the flattened size after convolutions
        if input_size == 64:
            fc_input_size = 256 * 4 * 4
        else:  # 28x28
            fc_input_size = 256 * 3 * 3
            
        self.fc1 = nn.Linear(fc_input_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Block 4
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        # Flatten and fully connected
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x


class QualityDigitDataset(Dataset):
    """Dataset with enhanced preprocessing to fix pixelation issues."""
    def __init__(self, samples, target_size=64, transform=None, show_comparison=False):
        self.samples = samples
        self.target_size = target_size
        self.transform = transform
        self.show_comparison = show_comparison
        
        if show_comparison and len(samples) > 0:
            self.show_preprocessing_comparison()

    def enhanced_preprocess(self, image_path):
        """Enhanced preprocessing that fixes pixelation issues"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Convert to grayscale carefully
            image = ImageOps.grayscale(image)
            
            # Apply slight Gaussian blur to reduce pixelation BEFORE resize
            image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
            
            # High-quality resize
            image = image.resize((self.target_size, self.target_size), Image.Resampling.LANCZOS)
            
            # Gentle contrast enhancement (not harsh)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.2)
            
            # Convert to array and normalize
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Auto-invert if background is light
            if np.mean(image_array) > 0.5:
                image_array = 1.0 - image_array
            
            return image_array
            
        except Exception as e:
            print(f"Error in enhanced_preprocess: {e}")
            return np.zeros((self.target_size, self.target_size), dtype=np.float32)

    def legacy_preprocess(self, image_path):
        """Old preprocessing method for comparison"""
        try:
            image = Image.open(image_path).convert('L')
            image = image.resize((28, 28), Image.Resampling.LANCZOS)
            
            # Harsh contrast enhancement (old method)
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)
            
            image_array = np.array(image, dtype=np.float32) / 255.0
            if np.mean(image_array) > 0.5:
                image_array = 1.0 - image_array
            return image_array
        except:
            return np.zeros((28, 28), dtype=np.float32)

    def show_preprocessing_comparison(self):
        """Show side-by-side comparison of old vs new preprocessing"""
        if not self.samples:
            return
            
        # Pick a few samples to show
        sample_indices = [0, min(5, len(self.samples)-1), min(10, len(self.samples)-1)]
        
        fig, axes = plt.subplots(len(sample_indices), 3, figsize=(12, 4*len(sample_indices)))
        if len(sample_indices) == 1:
            axes = axes.reshape(1, -1)
        
        for row, idx in enumerate(sample_indices):
            if idx >= len(self.samples):
                continue
                
            sample = self.samples[idx]
            
            # Original
            original = Image.open(sample.image.path).convert('RGB')
            axes[row, 0].imshow(original, cmap='gray' if len(np.array(original).shape)==2 else None)
            axes[row, 0].set_title(f'Original\nLabel: {sample.label}')
            axes[row, 0].axis('off')
            
            # Old method (28x28, harsh)
            old_img = self.legacy_preprocess(sample.image.path)
            axes[row, 1].imshow(old_img, cmap='gray')
            axes[row, 1].set_title('Old: 28x28, Harsh\n(Pixelated)')
            axes[row, 1].axis('off')
            
            # New method (64x64, gentle)
            new_img = self.enhanced_preprocess(sample.image.path)
            axes[row, 2].imshow(new_img, cmap='gray')
            axes[row, 2].set_title(f'New: {self.target_size}x{self.target_size}, Gentle\n(Smooth)')
            axes[row, 2].axis('off')
        
        plt.suptitle('🔍 Preprocessing Quality Comparison', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        print("\n" + "="*60)
        print("📊 QUALITY ANALYSIS:")
        print("  • LEFT: Original images as drawn")
        print("  • MIDDLE: Old method - harsh, pixelated, lossy")
        print("  • RIGHT: New method - smooth, detailed, preserves shape")
        print("="*60)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Use enhanced preprocessing
        image_array = self.enhanced_preprocess(sample.image.path)
        
        # Convert to PIL for transforms
        image = Image.fromarray((image_array * 255).astype(np.uint8), mode='L')
        
        # FIX: Always apply normalization to match training expectations
        if self.transform:
            image = self.transform(image)
        else:
            # CRITICAL FIX: Always normalize to [-1, 1] for consistency
            image = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])(image)
        
        return image, sample.label


class EnhancedDigitTrainer:
    """Enhanced trainer with quality fixes and better monitoring."""
    def __init__(self, target_size=64, batch_size=16, learning_rate=0.001, epochs=30):
        self.target_size = target_size
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 Enhanced Digit Trainer")
        print(f"📱 Device: {self.device}")
        print(f"🎯 Target size: {target_size}x{target_size}")

        self.models_dir = BASE_DIR / 'models'
        self.models_dir.mkdir(exist_ok=True)

    def debug_dataset(self):
        """Enhanced dataset debugging"""
        samples = DigitSample.objects.all()
        total_samples = samples.count()
        print(f"\n📊 DATASET ANALYSIS")
        print("="*50)
        print(f"Total samples: {total_samples}")
        
        if total_samples == 0:
            print("❌ ERROR: No samples found!")
            return False

        # Per-digit analysis
        digit_counts = {d: samples.filter(label=d).count() for d in range(10)}
        print("\nPer-digit distribution:")
        
        problem_digits = []
        for d, c in digit_counts.items():
            if c == 0:
                status = "❌ MISSING"
                problem_digits.append(d)
            elif c < 3:
                status = "⚠️  LOW"
                problem_digits.append(d)
            elif c < 10:
                status = "✅ OK"
            else:
                status = "✅ GOOD"
            print(f"  Digit {d}: {c:3d} samples [{status}]")

        if problem_digits:
            print(f"\n⚠️  Problem digits: {problem_digits}")
            if len([d for d, c in digit_counts.items() if c == 0]) > 0:
                print("❌ Cannot train with missing digits!")
                return False

        # Check for the specific digits that were misclassified
        critical_digits = [5, 6, 8, 9]
        print(f"\n🎯 Critical digits (5,6,8,9) check:")
        for d in critical_digits:
            c = digit_counts[d]
            status = "✅ OK" if c >= 5 else "⚠️  Need more"
            print(f"  Digit {d}: {c} samples [{status}]")

        print(f"\n🔍 Testing image loading...")
        for i, s in enumerate(samples[:3]):
            try:
                img = Image.open(s.image.path)
                print(f"  Sample {i}: ✅ size={img.size}, mode={img.mode}")
            except Exception as e:
                print(f"  Sample {i}: ❌ ERROR: {e}")
                return False

        return True

    def create_dataloaders(self):
        """Create data loaders with enhanced preprocessing"""
        samples = list(DigitSample.objects.all())
        if len(samples) < 10:
            raise ValueError(f"Need at least 10 samples, got {len(samples)}")

        # Shuffle for better distribution
        samples = shuffle(samples, random_state=42)

        # Smart splitting - ensure each split has all digits
        train_samples = []
        val_samples = []
        
        # Group by digit
        digit_groups = {}
        for sample in samples:
            if sample.label not in digit_groups:
                digit_groups[sample.label] = []
            digit_groups[sample.label].append(sample)
        
        # Split each digit group
        for digit, digit_samples in digit_groups.items():
            split = max(1, int(0.8 * len(digit_samples)))
            train_samples.extend(digit_samples[:split])
            val_samples.extend(digit_samples[split:])

        print(f"\n🔄 ENHANCED DATA PREPARATION")
        print(f"Train samples: {len(train_samples)}")
        print(f"Validation samples: {len(val_samples)}")

        # Enhanced transforms with conservative augmentation
        train_transform = transforms.Compose([
            transforms.RandomRotation(degrees=8, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), fill=0),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        # Create datasets with enhanced preprocessing
        train_ds = QualityDigitDataset(
            train_samples, 
            target_size=self.target_size, 
            transform=train_transform,
            show_comparison=True
        )
        val_ds = QualityDigitDataset(
            val_samples, 
            target_size=self.target_size, 
            transform=val_transform
        )

        train_loader = DataLoader(
            train_ds, 
            batch_size=self.batch_size, 
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )
        val_loader = DataLoader(
            val_ds, 
            batch_size=self.batch_size, 
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        # Debug first batch
        try:
            data, labels = next(iter(train_loader))
            print(f"\n🔍 Batch inspection:")
            print(f"  Data shape: {data.shape}")
            print(f"  Labels: {labels[:8].tolist()}")
            print(f"  Data range: {data.min().item():.3f} to {data.max().item():.3f}")
        except Exception as e:
            print(f"⚠️  Warning: Could not inspect batch: {e}")

        return train_loader, val_loader

    def train_enhanced_model(self):
        """Enhanced training with quality fixes"""
        print(f"\n🚀 ENHANCED TRAINING START")
        print("="*60)

        if not self.debug_dataset():
            print("❌ Dataset validation failed. Exiting.")
            return False

        # Create training record
        training_record = ModelTraining.objects.create(
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            total_samples=DigitSample.objects.count()
        )
        print(f"📝 Training record created: ID {training_record.id}")

        # Create data loaders
        train_loader, val_loader = self.create_dataloaders()
        
        # Create enhanced model
        model = ImprovedDigitCNN(input_size=self.target_size).to(self.device)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"\n🧠 Model: {total_params:,} parameters")

        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.7, patience=5, verbose=True
        )

        # Training tracking
        best_val_acc = 0.0
        train_losses = []
        val_accuracies = []
        patience = 8
        best_epoch = 0

        print(f"\n🏋️  Training for {self.epochs} epochs...")
        print("-" * 60)

        for epoch in range(1, self.epochs + 1):
            # Training phase
            model.train()
            epoch_loss = 0.0
            num_batches = 0
            correct_train = 0
            total_train = 0

            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)

                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1
                
                # Training accuracy
                _, predicted = output.max(1)
                total_train += target.size(0)
                correct_train += predicted.eq(target).sum().item()

                if batch_idx % 5 == 0:
                    progress = 100.0 * batch_idx / len(train_loader)
                    print(f"\rEpoch {epoch:2d}: [{progress:5.1f}%] Loss: {loss.item():.4f}", end='')

            avg_loss = epoch_loss / num_batches
            train_acc = correct_train / total_train
            train_losses.append(avg_loss)

            # Validation phase
            val_acc, val_results = self.detailed_validate(model, val_loader)
            val_accuracies.append(val_acc)

            print(f"\rEpoch {epoch:2d}/{self.epochs}: Train Loss: {avg_loss:.4f}, Train Acc: {train_acc:.3f}, Val Acc: {val_acc:.3f}")

            # Learning rate scheduling
            scheduler.step(val_acc)

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                
                enhanced_path = self.models_dir / "enhanced_digit_cnn_64x64.pth"
                legacy_path = self.models_dir / "digit_cnn.pth"
                
                model_state = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'target_size': self.target_size,
                    'model_type': 'enhanced64'
                }
                
                torch.save(model_state, enhanced_path)
                torch.save(model.state_dict(), legacy_path)
                
                print(f"  ✅ Best model saved: {val_acc:.3f} accuracy")

            # Early stopping
            if epoch - best_epoch >= patience:
                print(f"⏹️  Early stopping triggered after {patience} epochs without improvement")
                break

        # Update training record
        training_record.completed_at = datetime.now()
        training_record.final_accuracy = best_val_acc * 100
        training_record.final_loss = min(train_losses)
        training_record.save()

        print(f"\n✅ TRAINING COMPLETED")
        print(f"🎯 Best validation accuracy: {best_val_acc:.3f} ({best_val_acc*100:.1f}%)")
        print(f"📁 Model saved to: {self.models_dir}")

        # Load best model for analysis
        best_model_path = self.models_dir / "enhanced_digit_cnn_64x64.pth"
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Final analysis
        self.plot_training_results(train_losses, val_accuracies)
        self.comprehensive_evaluation(model, val_loader)

        return True

    def detailed_validate(self, model, val_loader):
        """Detailed validation with per-digit accuracy"""
        model.eval()
        correct = 0
        total = 0
        digit_correct = {i: 0 for i in range(10)}
        digit_total = {i: 0 for i in range(10)}
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                _, predicted = output.max(1)
                
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                # Per-digit tracking
                for i in range(len(target)):
                    digit = target[i].item()
                    digit_total[digit] += 1
                    if predicted[i].item() == digit:
                        digit_correct[digit] += 1
        
        accuracy = correct / total if total > 0 else 0
        
        # Calculate per-digit accuracies
        digit_accuracies = {}
        for digit in range(10):
            if digit_total[digit] > 0:
                digit_accuracies[digit] = digit_correct[digit] / digit_total[digit]
            else:
                digit_accuracies[digit] = 0
        
        return accuracy, {
            'overall_accuracy': accuracy,
            'digit_accuracies': digit_accuracies,
            'digit_totals': digit_total
        }

    def comprehensive_evaluation(self, model, val_loader):
        """Comprehensive model evaluation with focus on problem digits"""
        print(f"\n📊 COMPREHENSIVE EVALUATION")
        print("="*60)
        
        model.eval()
        all_preds = []
        all_targets = []
        digit_correct = {i: 0 for i in range(10)}
        digit_total = {i: 0 for i in range(10)}
        misclassified_samples = []
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                _, predicted = output.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                
                # Track per-digit and misclassifications
                for i in range(len(target)):
                    true_digit = target[i].item()
                    pred_digit = predicted[i].item()
                    
                    digit_total[true_digit] += 1
                    if pred_digit == true_digit:
                        digit_correct[true_digit] += 1
                    else:
                        if len(misclassified_samples) < 10:
                            misclassified_samples.append((
                                data[i].cpu(), true_digit, pred_digit
                            ))

        # Overall metrics
        overall_acc = sum(digit_correct.values()) / sum(digit_total.values())
        print(f"Overall Accuracy: {overall_acc:.3f} ({overall_acc*100:.1f}%)")
        
        # Per-digit accuracy with focus on problem digits
        print(f"\n🎯 Per-Digit Results:")
        problem_digits = [5, 6, 8, 9]
        
        for digit in range(10):
            if digit_total[digit] > 0:
                acc = digit_correct[digit] / digit_total[digit]
                status = "🎯" if digit in problem_digits else "  "
                improvement = "IMPROVED!" if digit in problem_digits and acc > 0.8 else ""
                print(f"{status} Digit {digit}: {acc:.3f} ({acc*100:.1f}%) - {digit_correct[digit]}/{digit_total[digit]} {improvement}")
            else:
                print(f"   Digit {digit}: No validation samples")

        # Confusion matrix
        if len(all_targets) > 0:
            cm = confusion_matrix(all_targets, all_preds)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=range(10), yticklabels=range(10))
            plt.title('Confusion Matrix - Enhanced Model')
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            plt.show()

        # Show misclassifications
        if misclassified_samples:
            self.visualize_misclassifications(misclassified_samples)
        else:
            print("🎉 No misclassifications found in validation set!")

        # Classification report
        if len(set(all_targets)) > 1:
            print(f"\n📈 Classification Report:")
            print(classification_report(all_targets, all_preds, digits=3))

    def visualize_misclassifications(self, misclassified_samples):
        """Visualize misclassified samples"""
        if not misclassified_samples:
            return
            
        print(f"\n🔍 Misclassification Analysis ({len(misclassified_samples)} samples):")
        
        plt.figure(figsize=(15, 4))
        for i, (img_tensor, true_label, pred_label) in enumerate(misclassified_samples):
            img = img_tensor.squeeze().numpy()
            
            # Denormalize for display
            img = (img + 1) / 2
            img = np.clip(img, 0, 1)
            
            plt.subplot(1, len(misclassified_samples), i + 1)
            plt.imshow(img, cmap='gray')
            plt.title(f"True: {true_label}\nPred: {pred_label}", fontsize=10)
            plt.axis('off')
        
        plt.suptitle("Misclassified Samples - Enhanced Model", fontsize=14)
        plt.tight_layout()
        plt.show()

    def plot_training_results(self, train_losses, val_accuracies):
        """Plot enhanced training results"""
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, 'b-', label='Training Loss', linewidth=2)
        plt.title('Training Loss Over Time')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        plt.plot([acc*100 for acc in val_accuracies], 'r-', label='Validation Accuracy', linewidth=2)
        plt.title('Validation Accuracy Over Time')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('Enhanced Model Training Results', fontsize=16)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    print("🚀 Enhanced Digit Recognition Training (FIXED VERSION)")
    print("✨ Fixed: Data normalization mismatch in __getitem__ method")
    print("="*70)
    
    # Create enhanced trainer with 64x64 resolution
    trainer = EnhancedDigitTrainer(
        target_size=64,
        batch_size=16,
        learning_rate=0.001,
        epochs=30
    )
    
    success = trainer.train_enhanced_model()
    
    if success:
        print("\n🎉 SUCCESS! Enhanced model trained with quality fixes.")
        print("📈 Expected improvements:")
        print("   • Better accuracy on digits 5, 6, 8, 9")
        print("   • Consistent normalization throughout pipeline")
        print("   • Reduced pixelation artifacts")
        print("   • More robust predictions")
    else:
        print("\n❌ Training failed. Check dataset and try again.")