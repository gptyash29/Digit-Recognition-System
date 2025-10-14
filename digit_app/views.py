from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.core.files.base import ContentFile
from django.db.models import Count
from .models import DigitSample, ModelTraining, PredictionLog
import json
import base64
import io
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
import numpy as np


# UPDATED: Use the same ImprovedDigitCNN architecture as in training
class ImprovedDigitCNN(nn.Module):
    """Improved CNN model - MUST match training architecture exactly"""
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


# UPDATED: Enhanced preprocessing function matching training pipeline
def enhanced_preprocess_image(image, target_size=64):
    """
    Enhanced preprocessing that matches training pipeline.
    CRITICAL: Must match QualityDigitDataset.enhanced_preprocess
    """
    try:
        # Convert to grayscale
        image = ImageOps.grayscale(image)
        
        # Apply slight Gaussian blur to reduce pixelation BEFORE resize
        image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # High-quality resize to target size
        image = image.resize((target_size, target_size), Image.Resampling.LANCZOS)
        
        # Gentle contrast enhancement
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.2)
        
        # Convert to array and normalize to [0, 1]
        image_array = np.array(image, dtype=np.float32) / 255.0
        
        # Auto-invert if background is light
        if np.mean(image_array) > 0.5:
            image_array = 1.0 - image_array
        
        # Convert to tensor and normalize to [-1, 1]
        # CRITICAL FIX: Must match training normalization!
        image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)
        image_tensor = (image_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
        
        return image_tensor
        
    except Exception as e:
        print(f"Error in enhanced_preprocess_image: {e}")
        return None


# Global model cache to avoid reloading on every prediction
_cached_model = None
_cached_device = None


def get_or_load_model():
    """Get cached model or load if not cached"""
    global _cached_model, _cached_device
    
    if _cached_model is None:
        model_path = os.path.join(settings.BASE_DIR, 'models', 'digit_cnn.pth')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError("Model not found. Please train the model first.")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model with correct architecture (64x64 input)
        model = ImprovedDigitCNN(input_size=64, dropout_rate=0.3).to(device)
        
        try:
            # Try loading as full checkpoint first
            checkpoint = torch.load(model_path, map_location=device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # Full checkpoint with metadata
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded model from checkpoint")
            else:
                # Direct state dict
                model.load_state_dict(checkpoint)
                print("✅ Loaded model from state dict")
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
        model.eval()  # Set to evaluation mode
        _cached_model = model
        _cached_device = device
    
    return _cached_model, _cached_device


def clear_model_cache():
    """Clear the cached model (call after retraining)"""
    global _cached_model, _cached_device
    _cached_model = None
    _cached_device = None


def home(request):
    """Main page with mode selection"""
    return render(request, 'digit_app/home.html')


def collect_data(request):
    """Data collection interface"""
    # Get sample counts for each digit
    digit_counts = {}
    for digit in range(10):
        count = DigitSample.objects.filter(label=digit).count()
        digit_counts[digit] = count
    
    context = {
        'digit_counts': digit_counts,
        'total_samples': sum(digit_counts.values())
    }
    return render(request, 'digit_app/collect_data.html', context)


def predict_digit(request):
    """Digit prediction interface"""
    # Get latest training info
    latest_training = ModelTraining.objects.filter(completed_at__isnull=False).order_by('-completed_at').first()
    
    # Check if model exists
    model_exists = os.path.exists(os.path.join(settings.BASE_DIR, 'models', 'digit_cnn.pth'))
    
    context = {
        'model_available': model_exists,
        'latest_training': latest_training
    }
    return render(request, 'digit_app/predict.html', context)


def view_dataset(request):
    """View collected dataset with pagination, filtering, and sorting"""
    from django.core.paginator import Paginator
    
    # Get all samples
    samples_query = DigitSample.objects.all()
    
    # Apply digit filter
    digit_filter = request.GET.get('digit')
    if digit_filter and digit_filter.isdigit():
        samples_query = samples_query.filter(label=int(digit_filter))
    
    # Apply sorting
    sort_order = request.GET.get('sort', 'newest')
    if sort_order == 'oldest':
        samples_query = samples_query.order_by('created_at')
    elif sort_order == 'digit_asc':
        samples_query = samples_query.order_by('label', '-created_at')
    elif sort_order == 'digit_desc':
        samples_query = samples_query.order_by('-label', '-created_at')
    else:  # newest (default)
        samples_query = samples_query.order_by('-created_at')
    
    # Pagination
    paginator = Paginator(samples_query, 50)  # Show 50 samples per page
    page_number = request.GET.get('page')
    samples = paginator.get_page(page_number)
    
    # Get statistics (for all samples, not just filtered)
    digit_counts = {}
    digit_stats = []  # List of (digit, count) tuples for template
    total_samples = 0
    
    for digit in range(10):
        count = DigitSample.objects.filter(label=digit).count()
        digit_counts[digit] = count
        digit_stats.append((digit, count))
        total_samples += count
    
    context = {
        'samples': samples,
        'digit_counts': digit_counts,
        'digit_stats': digit_stats,
        'digit_counts_json': json.dumps(digit_counts),
        'total_samples': total_samples,
        'paginator': paginator,
        'is_paginated': samples.has_other_pages(),
        'current_digit_filter': digit_filter,
        'current_sort_order': sort_order,
        'filtered_count': samples_query.count(),
    }
    return render(request, 'digit_app/dataset.html', context)


@csrf_exempt
@require_http_methods(["POST"])
def save_digit_sample(request):
    """Save a drawn digit sample with enhanced preprocessing"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        label = int(data.get('label'))
        
        # Decode base64 image
        format, imgstr = image_data.split(';base64,') 
        img_data = base64.b64decode(imgstr)
        
        # Process image - keep original size for storage
        image = Image.open(io.BytesIO(img_data))
        image = image.convert('L')
        
        # Save processed image
        img_io = io.BytesIO()
        image.save(img_io, format='PNG')
        img_file = ContentFile(img_io.getvalue(), name=f'digit_{label}_{DigitSample.objects.count()}.png')
        
        # Create database entry
        sample = DigitSample.objects.create(
            label=label,
            image=img_file
        )
        
        return JsonResponse({
            'success': True,
            'message': f'Digit {label} saved successfully!',
            'sample_id': sample.id
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error saving digit: {str(e)}'
        })


@csrf_exempt
@require_http_methods(["POST"])
def predict_drawn_digit(request):
    """Predict a drawn digit using enhanced preprocessing"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        
        # Check if model exists
        model_path = os.path.join(settings.BASE_DIR, 'models', 'digit_cnn.pth')
        if not os.path.exists(model_path):
            return JsonResponse({
                'success': False,
                'message': 'Model not found. Please train a model first.'
            })
        
        # Decode image
        format, imgstr = image_data.split(';base64,') 
        img_data = base64.b64decode(imgstr)
        image = Image.open(io.BytesIO(img_data))
        
        # UPDATED: Use enhanced preprocessing (64x64, matches training)
        img_tensor = enhanced_preprocess_image(image, target_size=64)
        if img_tensor is None:
            return JsonResponse({
                'success': False,
                'message': 'Failed to process image'
            })
        
        # Load model and predict
        model, device = get_or_load_model()
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted_digit = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_digit].item() * 100
        
        # Save prediction log with processed image (28x28 for storage)
        log_image = image.convert('L').resize((28, 28), Image.Resampling.LANCZOS)
        img_io = io.BytesIO()
        log_image.save(img_io, format='PNG')
        img_file = ContentFile(img_io.getvalue(), name=f'prediction_{predicted_digit}.png')
        
        PredictionLog.objects.create(
            predicted_digit=predicted_digit,
            confidence=confidence,
            image=img_file
        )
        
        # Get all probabilities for visualization
        all_probs = {i: float(probabilities[0][i].item() * 100) for i in range(10)}
        
        return JsonResponse({
            'success': True,
            'predicted_digit': predicted_digit,
            'confidence': round(confidence, 2),
            'all_probabilities': all_probs
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error predicting digit: {str(e)}'
        })


def training_status(request):
    """Get training status and history"""
    trainings = ModelTraining.objects.all().order_by('-started_at')[:10]
    
    context = {
        'trainings': trainings,
        'has_model': os.path.exists(os.path.join(settings.BASE_DIR, 'models', 'digit_cnn.pth'))
    }
    return render(request, 'digit_app/training_status.html', context)


def dataset_stats(request):
    """API endpoint for dataset statistics"""
    digit_counts = {}
    for digit in range(10):
        count = DigitSample.objects.filter(label=digit).count()
        digit_counts[str(digit)] = count
    
    return JsonResponse({
        'digit_counts': digit_counts,
        'total_samples': sum(digit_counts.values())
    })


@csrf_exempt
@require_http_methods(["DELETE"])
def delete_sample(request, sample_id):
    """Delete a specific digit sample"""
    try:
        # Get the sample
        sample = DigitSample.objects.get(id=sample_id)
        
        # Delete the image file from filesystem if it exists
        if sample.image and os.path.exists(sample.image.path):
            os.remove(sample.image.path)
        
        # Delete the database record
        sample.delete()
        
        return JsonResponse({
            'success': True,
            'message': 'Sample deleted successfully'
        })
        
    except DigitSample.DoesNotExist:
        return JsonResponse({
            'success': False,
            'message': 'Sample not found'
        }, status=404)
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error deleting sample: {str(e)}'
        }, status=500)


@csrf_exempt
@require_http_methods(["DELETE"])
def clear_dataset(request):
    """Clear all samples from dataset"""
    try:
        # Get all samples
        samples = DigitSample.objects.all()
        
        # Delete all image files
        for sample in samples:
            if sample.image and os.path.exists(sample.image.path):
                try:
                    os.remove(sample.image.path)
                except OSError:
                    pass  # File might already be deleted
        
        # Delete all records
        count = samples.count()
        samples.delete()
        
        return JsonResponse({
            'success': True,
            'message': f'Successfully deleted {count} samples'
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error clearing dataset: {str(e)}'
        }, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def start_training(request):
    """API endpoint to start model training"""
    try:
        # Check if we have enough samples
        total_samples = DigitSample.objects.count()
        if total_samples < 10:
            return JsonResponse({
                'success': False,
                'message': f'Need at least 10 samples to train. Currently have {total_samples}.'
            })
        
        # Check digit distribution
        digit_counts = {}
        for digit in range(10):
            count = DigitSample.objects.filter(label=digit).count()
            digit_counts[digit] = count
        
        represented_digits = [digit for digit, count in digit_counts.items() if count > 0]
        if len(represented_digits) < 3:
            return JsonResponse({
                'success': False,
                'message': f'Need samples for at least 3 different digits. Currently have: {represented_digits}'
            })
        
        # Clear model cache so next prediction uses new model
        clear_model_cache()
        
        # Create training record
        training_record = ModelTraining.objects.create(
            epochs=30,  # Updated to match enhanced trainer
            batch_size=16,  # Updated to match enhanced trainer
            learning_rate=0.001,
            total_samples=total_samples
        )
        
        return JsonResponse({
            'success': True,
            'message': 'Training session created. Run the training script to begin.',
            'training_id': training_record.id,
            'instructions': 'Run "python train_model.py" in your terminal to start training with the enhanced model (64x64, improved preprocessing).'
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error starting training: {str(e)}'
        })


@csrf_exempt
@require_http_methods(["POST"])
def reload_model(request):
    """Force reload the model cache (useful after retraining)"""
    try:
        clear_model_cache()
        return JsonResponse({
            'success': True,
            'message': 'Model cache cleared. Next prediction will load the latest model.'
        })
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error reloading model: {str(e)}'
        })