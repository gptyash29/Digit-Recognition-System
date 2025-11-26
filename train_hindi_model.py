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
from PIL import Image, ImageFilter, ImageOps, ImageEnhance, ImageFont, ImageDraw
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

from digit_app.models import HindiCharacterSample, HindiModelTraining


# Hindi Consonants (क to ह)
HINDI_CONSONANTS = [
    'क', 'ख', 'ग', 'घ', 'ङ',  # क-वर्ग
    'च', 'छ', 'ज', 'झ', 'ञ',  # च-वर्ग
    'ट', 'ठ', 'ड', 'ढ', 'ण',  # ट-वर्ग
    'त', 'थ', 'द', 'ध', 'न',  # त-वर्ग
    'प', 'फ', 'ब', 'भ', 'म',  # प-वर्ग
    'य', 'र', 'ल', 'व',        # अंतःस्थ
    'श', 'ष', 'स', 'ह',        # ऊष्म
    'क्ष', 'त्र', 'ज्ञ'          # संयुक्त
]

# Create character to index mapping
CHAR_TO_IDX = {char: idx for idx, char in enumerate(HINDI_CONSONANTS)}
IDX_TO_CHAR = {idx: char for char, idx in CHAR_TO_IDX.items()}
NUM_CLASSES = len(HINDI_CONSONANTS)


class HindiCharacterCNN(nn.Module):
    """CNN model for Hindi character recognition (36 classes)"""
    def __init__(self, input_size=64, num_classes=36, dropout_rate=0.3):
        super(HindiCharacterCNN, self).__init__()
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
        
        # Calculate flattened size
        if input_size == 64:
            fc_input_size = 256 * 4 * 4  # After 4 pooling layers: 64->32->16->8->4
        else:
            fc_input_size = 256 * 3 * 3
        
        # Fully connected layers
        self.fc1 = nn.Linear(fc_input_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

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


class HindiCharacterDataset(Dataset):
    """Dataset for Hindi character samples with enhanced preprocessing"""
    def __init__(self, samples, target_size=64, transform=None):
        self.samples = samples
        self.target_size = target_size
        self.transform = transform

    def enhanced_preprocess(self, image_path):
        """Enhanced preprocessing for Hindi characters"""
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Convert to grayscale
            image = ImageOps.grayscale(image)
            
            # Apply slight Gaussian blur to reduce pixelation
            image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
            
            # High-quality resize
            image = image.resize((self.target_size, self.target_size), Image.Resampling.LANCZOS)
            
            # Gentle contrast enhancement
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.2)
            
            # Convert to array and normalize
            image_array = np.array(image, dtype=np.float32) / 255.0
            
            # Auto-invert if background is light
            if np.mean(image_array) > 0.5:
                image_array = 1.0 - image_array
            
            return image_array
            
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return np.zeros((self.target_size, self.target_size), dtype=np.float32)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Use enhanced preprocessing
        image_array = self.enhanced_preprocess(sample.image.path)
        
        # Convert to PIL for transforms
        image = Image.fromarray((image_array * 255).astype(np.uint8), mode='L')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        else:
            image = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,))
            ])(image)
        
        return image, sample.label


class HindiCharacterTrainer:
    """Trainer for Hindi character recognition"""
    def __init__(self, target_size=64, batch_size=16, learning_rate=0.001, epochs=40):
        self.target_size = target_size
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("=" * 70)
        print("🇮🇳 HINDI VARNAMALA RECOGNITION TRAINING")
        print("=" * 70)
        print(f"📱 Device: {self.device}")
        print(f"🎯 Target size: {target_size}x{target_size}")
        print(f"📚 Classes: {NUM_CLASSES} Hindi consonants")
        print(f"🔤 Characters: {', '.join(HINDI_CONSONANTS[:10])}...")
        
        self.models_dir = BASE_DIR / 'models' / 'hindi'
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def debug_dataset(self):
        """Debug and analyze dataset"""
        samples = HindiCharacterSample.objects.all()
        total_samples = samples.count()
        
        print(f"\n📊 DATASET ANALYSIS")
        print("=" * 70)
        print(f"Total samples: {total_samples}")
        
        if total_samples == 0:
            print("❌ ERROR: No samples found!")
            print("\n💡 TIP: Use the web interface to collect Hindi character samples")
            return False
        
        # Per-character analysis
        char_counts = {}
        for char_idx in range(NUM_CLASSES):
            count = samples.filter(label=char_idx).count()
            char_counts[char_idx] = count
        
        print(f"\n📈 Per-Character Distribution:")
        print("-" * 70)
        
        problem_chars = []
        for char_idx, count in char_counts.items():
            char = IDX_TO_CHAR[char_idx]
            if count == 0:
                status = "❌ MISSING"
                problem_chars.append(char)
            elif count < 5:
                status = "⚠️  LOW"
                problem_chars.append(char)
            elif count < 10:
                status = "✅ OK"
            else:
                status = "✅ GOOD"
            print(f"  {char} (idx {char_idx:2d}): {count:3d} samples [{status}]")
        
        if problem_chars:
            print(f"\n⚠️  Characters needing more samples: {', '.join(problem_chars)}")
            missing = [c for idx, c in IDX_TO_CHAR.items() if char_counts[idx] == 0]
            if missing:
                print(f"❌ Cannot train with missing characters: {', '.join(missing)}")
                return False
        
        # Test image loading
        print(f"\n🔍 Testing image loading (first 3 samples)...")
        for i, s in enumerate(samples[:3]):
            try:
                img = Image.open(s.image.path)
                char = IDX_TO_CHAR.get(s.label, '?')
                print(f"  Sample {i}: ✅ Character '{char}', size={img.size}, mode={img.mode}")
            except Exception as e:
                print(f"  Sample {i}: ❌ ERROR: {e}")
                return False
        
        return True

    def create_dataloaders(self):
        """Create data loaders with proper splitting"""
        samples = list(HindiCharacterSample.objects.all())
        if len(samples) < 20:
            raise ValueError(f"Need at least 20 samples, got {len(samples)}")
        
        # Shuffle
        samples = shuffle(samples, random_state=42)
        
        # Smart splitting - ensure each split has all characters
        train_samples = []
        val_samples = []
        
        # Group by character
        char_groups = {}
        for sample in samples:
            if sample.label not in char_groups:
                char_groups[sample.label] = []
            char_groups[sample.label].append(sample)
        
        # Split each character group (80-20 split)
        for char_idx, char_samples in char_groups.items():
            split = max(1, int(0.8 * len(char_samples)))
            train_samples.extend(char_samples[:split])
            val_samples.extend(char_samples[split:])
        
        print(f"\n🔄 DATA PREPARATION")
        print(f"Train samples: {len(train_samples)}")
        print(f"Validation samples: {len(val_samples)}")
        
        # Enhanced transforms with conservative augmentation
        train_transform = transforms.Compose([
            transforms.RandomRotation(degrees=10, fill=0),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), fill=0),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        val_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        # Create datasets
        train_ds = HindiCharacterDataset(train_samples, self.target_size, train_transform)
        val_ds = HindiCharacterDataset(val_samples, self.target_size, val_transform)
        
        # Create loaders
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
            print(f"\n🔍 Batch Inspection:")
            print(f"  Data shape: {data.shape}")
            print(f"  Labels: {labels[:min(8, len(labels))].tolist()}")
            print(f"  Characters: {', '.join([IDX_TO_CHAR[l.item()] for l in labels[:min(8, len(labels))]])}")
            print(f"  Data range: {data.min().item():.3f} to {data.max().item():.3f}")
        except Exception as e:
            print(f"⚠️  Warning: Could not inspect batch: {e}")
        
        return train_loader, val_loader

    def train_model(self):
        """Train the Hindi character recognition model"""
        print(f"\n🚀 TRAINING START")
        print("=" * 70)
        
        if not self.debug_dataset():
            print("❌ Dataset validation failed. Please collect more samples.")
            return False
        
        # Create training record
        training_record = HindiModelTraining.objects.create(
            epochs=self.epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            total_samples=HindiCharacterSample.objects.count()
        )
        print(f"📝 Training record created: ID {training_record.id}")
        
        # Create data loaders
        train_loader, val_loader = self.create_dataloaders()
        
        # Create model
        model = HindiCharacterCNN(
            input_size=self.target_size,
            num_classes=NUM_CLASSES
        ).to(self.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"🧠 Model: {total_params:,} parameters")
        
        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )
        
        # Training tracking
        best_val_acc = 0.0
        train_losses = []
        val_accuracies = []
        patience = 10
        best_epoch = 0
        
        print(f"\n🏋️  Training for {self.epochs} epochs...")
        print("-" * 70)
        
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
                
                # Gradient clipping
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
            val_acc = self.validate(model, val_loader)
            val_accuracies.append(val_acc)
            
            print(f"\rEpoch {epoch:2d}/{self.epochs}: Train Loss: {avg_loss:.4f}, Train Acc: {train_acc:.3f}, Val Acc: {val_acc:.3f}")
            
            # Learning rate scheduling
            scheduler.step(val_acc)
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                
                model_path = self.models_dir / "hindi_character_cnn.pth"
                
                model_state = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'target_size': self.target_size,
                    'num_classes': NUM_CLASSES,
                    'char_to_idx': CHAR_TO_IDX,
                    'idx_to_char': IDX_TO_CHAR
                }
                
                torch.save(model_state, model_path)
                print(f"  ✅ Best model saved: {val_acc:.3f} accuracy")
            
            # Early stopping
            if epoch - best_epoch >= patience:
                print(f"⏹️  Early stopping after {patience} epochs without improvement")
                break
        
        # Update training record
        training_record.completed_at = datetime.now()
        training_record.final_accuracy = best_val_acc * 100
        training_record.save()
        
        print(f"\n✅ TRAINING COMPLETED")
        print(f"🎯 Best validation accuracy: {best_val_acc:.3f} ({best_val_acc*100:.1f}%)")
        print(f"📁 Model saved to: {model_path}")
        
        # Load best model for evaluation
        checkpoint = torch.load(model_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Final evaluation
        self.plot_training_results(train_losses, val_accuracies)
        self.comprehensive_evaluation(model, val_loader)
        
        return True

    def validate(self, model, val_loader):
        """Validation function"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                _, predicted = output.max(1)
                
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        return correct / total if total > 0 else 0

    def comprehensive_evaluation(self, model, val_loader):
        """Comprehensive evaluation with per-character analysis"""
        print(f"\n📊 COMPREHENSIVE EVALUATION")
        print("=" * 70)
        
        model.eval()
        all_preds = []
        all_targets = []
        char_correct = {i: 0 for i in range(NUM_CLASSES)}
        char_total = {i: 0 for i in range(NUM_CLASSES)}
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = model(data)
                _, predicted = output.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                
                for i in range(len(target)):
                    true_char = target[i].item()
                    pred_char = predicted[i].item()
                    
                    char_total[true_char] += 1
                    if pred_char == true_char:
                        char_correct[true_char] += 1
        
        # Overall accuracy
        overall_acc = sum(char_correct.values()) / sum(char_total.values())
        print(f"Overall Accuracy: {overall_acc:.3f} ({overall_acc*100:.1f}%)")
        
        # Per-character accuracy
        print(f"\n🔤 Per-Character Accuracy:")
        print("-" * 70)
        for char_idx in range(NUM_CLASSES):
            char = IDX_TO_CHAR[char_idx]
            if char_total[char_idx] > 0:
                acc = char_correct[char_idx] / char_total[char_idx]
                status = "✅" if acc >= 0.8 else "⚠️ "
                print(f"{status} {char} : {acc:.3f} ({acc*100:.1f}%) - {char_correct[char_idx]}/{char_total[char_idx]}")
            else:
                print(f"   {char} : No validation samples")
        
        # Confusion matrix
        if len(all_targets) > 0 and len(set(all_targets)) > 1:
            cm = confusion_matrix(all_targets, all_preds)
            plt.figure(figsize=(14, 12))
            
            # Use Hindi characters as labels
            char_labels = [IDX_TO_CHAR[i] for i in range(NUM_CLASSES)]
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=char_labels, yticklabels=char_labels)
            plt.title('Confusion Matrix - Hindi Characters', fontsize=16)
            plt.xlabel('Predicted Character')
            plt.ylabel('True Character')
            plt.tight_layout()
            
            # Save confusion matrix
            cm_path = self.models_dir / 'confusion_matrix.png'
            plt.savefig(cm_path, dpi=150, bbox_inches='tight')
            print(f"\n📊 Confusion matrix saved to: {cm_path}")
            plt.show()
        
        # Classification report
        if len(set(all_targets)) > 1:
            print(f"\n📈 Classification Report:")
            target_names = [IDX_TO_CHAR[i] for i in sorted(set(all_targets))]
            print(classification_report(all_targets, all_preds, 
                                      target_names=target_names, digits=3))

    def plot_training_results(self, train_losses, val_accuracies):
        """Plot training results"""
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
        
        plt.suptitle('Hindi Character Recognition - Training Results', fontsize=16)
        plt.tight_layout()
        
        # Save plot
        plot_path = self.models_dir / 'training_history.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"📊 Training history saved to: {plot_path}")
        plt.show()


def main():
    """Main training function"""
    print("🇮🇳 HINDI VARNAMALA RECOGNITION TRAINING")
    print("=" * 70)
    print(f"Total characters: {NUM_CLASSES}")
    print(f"Characters: {', '.join(HINDI_CONSONANTS)}")
    print("=" * 70)
    
    # Create trainer
    trainer = HindiCharacterTrainer(
        target_size=64,
        batch_size=16,
        learning_rate=0.001,
        epochs=40
    )
    
    success = trainer.train_model()
    
    if success:
        print("\n🎉 SUCCESS! Hindi character recognition model trained successfully!")
        print("\n📌 Next Steps:")
        print("   1. Test predictions through the web interface")
        print("   2. Collect more samples for low-accuracy characters")
        print("   3. Retrain to improve accuracy")
    else:
        print("\n❌ Training failed. Please collect more samples and try again.")


if __name__ == "__main__":
    main()