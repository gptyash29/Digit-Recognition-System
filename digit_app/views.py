from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.core.files.base import ContentFile
from django.db.models import Count
from .models import (
    DigitSample, 
    ModelTraining, 
    PredictionLog,
    HindiCharacterSample,
    HindiModelTraining,
    HindiPredictionLog
)
from .hindi_constants import HINDI_CONSONANTS, CHAR_TO_IDX, IDX_TO_CHAR
import json
import base64
import io
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps, ImageEnhance
import numpy as np


# ==================== DIGIT RECOGNITION MODEL ====================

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


# ==================== HINDI CHARACTER RECOGNITION MODEL ====================

class HindiCharacterCNN(nn.Module):
    """
    CNN model for Hindi character recognition (36 consonants)
    MUST match training architecture exactly
    """
    def __init__(self, input_size=64, num_classes=36, dropout_rate=0.3):
        super(HindiCharacterCNN, self).__init__()
        self.input_size = input_size
        self.num_classes = num_classes
        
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
        # For 64x64 input: 64 -> 32 -> 16 -> 8 -> 4
        fc_input_size = 256 * 4 * 4
            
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


# ==================== PREPROCESSING FUNCTIONS ====================

def enhanced_preprocess_image(image, target_size=64):
    """
    Enhanced preprocessing that matches training pipeline.
    CRITICAL: Must match training dataset preprocessing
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
        # CRITICAL: Must match training normalization!
        image_tensor = torch.from_numpy(image_array).unsqueeze(0).unsqueeze(0)
        image_tensor = (image_tensor - 0.5) / 0.5  # Normalize to [-1, 1]
        
        return image_tensor
        
    except Exception as e:
        print(f"Error in enhanced_preprocess_image: {e}")
        return None


# ==================== MODEL CACHING - DIGIT RECOGNITION ====================

# Global model cache to avoid reloading on every prediction
_cached_digit_model = None
_cached_digit_device = None


def get_or_load_digit_model():
    """Get cached digit model or load if not cached"""
    global _cached_digit_model, _cached_digit_device
    
    if _cached_digit_model is None:
        model_path = os.path.join(settings.BASE_DIR, 'models', 'digit_cnn.pth')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError("Digit model not found. Please train the model first.")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model with correct architecture (64x64 input)
        model = ImprovedDigitCNN(input_size=64, dropout_rate=0.3).to(device)
        
        try:
            checkpoint = torch.load(model_path, map_location=device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded digit model from checkpoint")
            else:
                model.load_state_dict(checkpoint)
                print("✅ Loaded digit model from state dict")
                
        except Exception as e:
            print(f"❌ Error loading digit model: {e}")
            raise
        
        model.eval()
        _cached_digit_model = model
        _cached_digit_device = device
    
    return _cached_digit_model, _cached_digit_device


def clear_digit_model_cache():
    """Clear the cached digit model (call after retraining)"""
    global _cached_digit_model, _cached_digit_device
    _cached_digit_model = None
    _cached_digit_device = None


# ==================== MODEL CACHING - HINDI RECOGNITION ====================

# Global Hindi model cache
_cached_hindi_model = None
_cached_hindi_device = None


def get_or_load_hindi_model():
    """Get cached Hindi model or load if not cached"""
    global _cached_hindi_model, _cached_hindi_device
    
    if _cached_hindi_model is None:
        model_path = os.path.join(settings.BASE_DIR, 'models', 'hindi', 'hindi_character_cnn.pth')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError("Hindi model not found. Please train the model first.")
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Create model with correct architecture (64x64 input, 36 classes)
        model = HindiCharacterCNN(input_size=64, num_classes=36, dropout_rate=0.3).to(device)
        
        try:
            checkpoint = torch.load(model_path, map_location=device)
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded Hindi model from checkpoint")
            else:
                model.load_state_dict(checkpoint)
                print("✅ Loaded Hindi model from state dict")
                
        except Exception as e:
            print(f"❌ Error loading Hindi model: {e}")
            raise
        
        model.eval()
        _cached_hindi_model = model
        _cached_hindi_device = device
    
    return _cached_hindi_model, _cached_hindi_device


def clear_hindi_model_cache():
    """Clear the cached Hindi model (call after retraining)"""
    global _cached_hindi_model, _cached_hindi_device
    _cached_hindi_model = None
    _cached_hindi_device = None


# ==================== DIGIT RECOGNITION VIEWS ====================

def home(request):
    """Main page with mode selection"""
    return render(request, 'digit_app/home.html')


def collect_data(request):
    """Data collection interface"""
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
    latest_training = ModelTraining.objects.filter(completed_at__isnull=False).order_by('-completed_at').first()
    model_exists = os.path.exists(os.path.join(settings.BASE_DIR, 'models', 'digit_cnn.pth'))
    
    context = {
        'model_available': model_exists,
        'latest_training': latest_training
    }
    return render(request, 'digit_app/predict.html', context)


def view_dataset(request):
    """View collected dataset with pagination, filtering, and sorting"""
    from django.core.paginator import Paginator
    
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
    paginator = Paginator(samples_query, 50)
    page_number = request.GET.get('page')
    samples = paginator.get_page(page_number)
    
    # Get statistics
    digit_counts = {}
    digit_stats = []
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
        
        # Process image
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
    """Predict a drawn digit using enhanced preprocessing and cached model"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        
        # Decode image
        format, imgstr = image_data.split(';base64,') 
        img_data = base64.b64decode(imgstr)
        image = Image.open(io.BytesIO(img_data))
        
        # Use enhanced preprocessing (64x64, matches training)
        img_tensor = enhanced_preprocess_image(image, target_size=64)
        if img_tensor is None:
            return JsonResponse({
                'success': False,
                'message': 'Failed to process image'
            })
        
        # Load cached model and predict
        model, device = get_or_load_digit_model()
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted_digit = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_digit].item() * 100
        
        # Save prediction log
        log_image = image.convert('L').resize((28, 28), Image.Resampling.LANCZOS)
        img_io = io.BytesIO()
        log_image.save(img_io, format='PNG')
        img_file = ContentFile(img_io.getvalue(), name=f'prediction_{predicted_digit}.png')
        
        PredictionLog.objects.create(
            predicted_digit=predicted_digit,
            confidence=confidence,
            image=img_file
        )
        
        # Get all probabilities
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
        sample = DigitSample.objects.get(id=sample_id)
        
        if sample.image and os.path.exists(sample.image.path):
            os.remove(sample.image.path)
        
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
        samples = DigitSample.objects.all()
        
        for sample in samples:
            if sample.image and os.path.exists(sample.image.path):
                try:
                    os.remove(sample.image.path)
                except OSError:
                    pass
        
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
    """API endpoint to start digit model training"""
    try:
        total_samples = DigitSample.objects.count()
        if total_samples < 10:
            return JsonResponse({
                'success': False,
                'message': f'Need at least 10 samples to train. Currently have {total_samples}.'
            })
        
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
        
        # Clear model cache
        clear_digit_model_cache()
        
        training_record = ModelTraining.objects.create(
            epochs=30,
            batch_size=16,
            learning_rate=0.001,
            total_samples=total_samples
        )
        
        return JsonResponse({
            'success': True,
            'message': 'Training session created. Run the training script to begin.',
            'training_id': training_record.id,
            'instructions': 'Run "python train_model.py" in your terminal to start training.'
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error starting training: {str(e)}'
        })


@csrf_exempt
@require_http_methods(["POST"])
def reload_model(request):
    """Force reload the digit model cache"""
    try:
        clear_digit_model_cache()
        return JsonResponse({
            'success': True,
            'message': 'Digit model cache cleared. Next prediction will load the latest model.'
        })
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error reloading model: {str(e)}'
        })


# ==================== HINDI CHARACTER RECOGNITION VIEWS ====================

def hindi_collect_data(request):
    """Hindi character data collection interface"""
    char_counts = {}
    for idx, char in enumerate(HINDI_CONSONANTS):
        count = HindiCharacterSample.objects.filter(label=idx).count()
        char_counts[char] = count
    
    context = {
        'characters': HINDI_CONSONANTS,
        'char_counts': char_counts,
        'total_samples': sum(char_counts.values())
    }
    return render(request, 'digit_app/hindi_collect.html', context)


@csrf_exempt
@require_http_methods(["POST"])
def save_hindi_sample(request):
    """Save a drawn Hindi character sample"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        character = data.get('character')
        
        # Get label from character
        label = CHAR_TO_IDX.get(character)
        if label is None:
            return JsonResponse({
                'success': False,
                'message': f'Invalid character: {character}'
            })
        
        # Decode base64 image
        format, imgstr = image_data.split(';base64,')
        img_data = base64.b64decode(imgstr)
        
        # Process image
        image = Image.open(io.BytesIO(img_data))
        image = image.convert('L')
        image = image.resize((64, 64), Image.Resampling.LANCZOS)
        
        # Save processed image
        img_io = io.BytesIO()
        image.save(img_io, format='PNG')
        img_file = ContentFile(img_io.getvalue(), 
                              name=f'hindi_{character}_{HindiCharacterSample.objects.count()}.png')
        
        # Create database entry
        sample = HindiCharacterSample.objects.create(
            label=label,
            character=character,
            image=img_file
        )
        
        return JsonResponse({
            'success': True,
            'message': f'Character {character} saved successfully!',
            'sample_id': sample.id
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error saving character: {str(e)}'
        })


def hindi_predict(request):
    """Hindi character prediction interface"""
    model_path = os.path.join(settings.BASE_DIR, 'models', 'hindi', 'hindi_character_cnn.pth')
    model_available = os.path.exists(model_path)
    
    # Get latest training info
    latest_training = HindiModelTraining.objects.filter(completed_at__isnull=False).order_by('-completed_at').first()
    
    context = {
        'model_available': model_available,
        'characters': HINDI_CONSONANTS,
        'latest_training': latest_training
    }
    return render(request, 'digit_app/hindi_predict.html', context)


@csrf_exempt
@require_http_methods(["POST"])
def predict_hindi_character(request):
    """Predict a drawn Hindi character using enhanced preprocessing and cached model"""
    try:
        data = json.loads(request.body)
        image_data = data.get('image')
        
        # Decode image
        format, imgstr = image_data.split(';base64,')
        img_data = base64.b64decode(imgstr)
        image = Image.open(io.BytesIO(img_data))
        
        # Use enhanced preprocessing (64x64, matches training)
        img_tensor = enhanced_preprocess_image(image, target_size=64)
        if img_tensor is None:
            return JsonResponse({
                'success': False,
                'message': 'Failed to process image'
            })
        
        # Load cached model and predict
        model, device = get_or_load_hindi_model()
        img_tensor = img_tensor.to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            probabilities = F.softmax(output, dim=1)
            predicted_idx = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_idx].item() * 100
        
        predicted_char = IDX_TO_CHAR[predicted_idx]
        
        # Save prediction log
        log_image = image.convert('L').resize((64, 64), Image.Resampling.LANCZOS)
        img_io = io.BytesIO()
        log_image.save(img_io, format='PNG')
        img_file = ContentFile(img_io.getvalue(), name=f'hindi_pred_{predicted_char}.png')
        
        HindiPredictionLog.objects.create(
            predicted_character=predicted_char,
            predicted_label=predicted_idx,
            confidence=confidence,
            image=img_file
        )
        
        # Get top 5 predictions
        top5_probs = torch.topk(probabilities, 5, dim=1)
        top5_predictions = [
            {
                'character': IDX_TO_CHAR[idx.item()],
                'probability': prob.item() * 100
            }
            for prob, idx in zip(top5_probs.values[0], top5_probs.indices[0])
        ]
        
        return JsonResponse({
            'success': True,
            'predicted_character': predicted_char,
            'predicted_label': predicted_idx,
            'confidence': round(confidence, 2),
            'top5_predictions': top5_predictions
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error predicting character: {str(e)}'
        })


def hindi_dataset_view(request):
    """View Hindi character dataset"""
    from django.core.paginator import Paginator
    
    samples_query = HindiCharacterSample.objects.all()
    
    # Apply character filter
    char_filter = request.GET.get('character')
    if char_filter and char_filter in HINDI_CONSONANTS:
        label = CHAR_TO_IDX[char_filter]
        samples_query = samples_query.filter(label=label)
    
    # Apply sorting
    sort_order = request.GET.get('sort', 'newest')
    if sort_order == 'oldest':
        samples_query = samples_query.order_by('created_at')
    elif sort_order == 'char_asc':
        samples_query = samples_query.order_by('label', '-created_at')
    elif sort_order == 'char_desc':
        samples_query = samples_query.order_by('-label', '-created_at')
    else:
        samples_query = samples_query.order_by('-created_at')
    
    # Pagination
    paginator = Paginator(samples_query, 50)
    page_number = request.GET.get('page')
    samples = paginator.get_page(page_number)
    
    # Get statistics
    char_counts = {}
    char_stats = []
    total_samples = 0
    
    for idx, char in enumerate(HINDI_CONSONANTS):
        count = HindiCharacterSample.objects.filter(label=idx).count()
        char_counts[char] = count
        char_stats.append((char, count))
        total_samples += count
    
    context = {
        'samples': samples,
        'char_counts': char_counts,
        'char_stats': char_stats,
        'characters': HINDI_CONSONANTS,
        'total_samples': total_samples,
        'paginator': paginator,
        'is_paginated': samples.has_other_pages(),
        'current_char_filter': char_filter,
        'current_sort_order': sort_order,
        'filtered_count': samples_query.count(),
    }
    return render(request, 'digit_app/hindi_dataset.html', context)


def hindi_training_status(request):
    """Get Hindi training status and history"""
    trainings = HindiModelTraining.objects.all().order_by('-started_at')[:10]
    
    context = {
        'trainings': trainings,
        'has_model': os.path.exists(os.path.join(settings.BASE_DIR, 'models', 'hindi', 'hindi_character_cnn.pth'))
    }
    return render(request, 'digit_app/hindi_training_status.html', context)


def hindi_dataset_stats(request):
    """API endpoint for Hindi dataset statistics"""
    char_counts = {}
    for idx, char in enumerate(HINDI_CONSONANTS):
        count = HindiCharacterSample.objects.filter(label=idx).count()
        char_counts[char] = count
    
    return JsonResponse({
        'char_counts': char_counts,
        'total_samples': sum(char_counts.values())
    })


@csrf_exempt
@require_http_methods(["DELETE"])
def delete_hindi_sample(request, sample_id):
    """Delete a specific Hindi character sample"""
    try:
        sample = HindiCharacterSample.objects.get(id=sample_id)
        
        if sample.image and os.path.exists(sample.image.path):
            os.remove(sample.image.path)
        
        sample.delete()
        
        return JsonResponse({
            'success': True,
            'message': 'Hindi sample deleted successfully'
        })
        
    except HindiCharacterSample.DoesNotExist:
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
def clear_hindi_dataset(request):
    """Clear all Hindi character samples from dataset"""
    try:
        samples = HindiCharacterSample.objects.all()
        
        for sample in samples:
            if sample.image and os.path.exists(sample.image.path):
                try:
                    os.remove(sample.image.path)
                except OSError:
                    pass
        
        count = samples.count()
        samples.delete()
        
        return JsonResponse({
            'success': True,
            'message': f'Successfully deleted {count} Hindi samples'
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error clearing Hindi dataset: {str(e)}'
        }, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def start_hindi_training(request):
    """API endpoint to start Hindi model training"""
    try:
        total_samples = HindiCharacterSample.objects.count()
        if total_samples < 36:
            return JsonResponse({
                'success': False,
                'message': f'Need at least 36 samples (1 per character) to train. Currently have {total_samples}.'
            })
        
        # Check character distribution
        char_counts = {}
        for idx, char in enumerate(HINDI_CONSONANTS):
            count = HindiCharacterSample.objects.filter(label=idx).count()
            char_counts[char] = count
        
        represented_chars = [char for char, count in char_counts.items() if count > 0]
        if len(represented_chars) < 10:
            return JsonResponse({
                'success': False,
                'message': f'Need samples for at least 10 different characters. Currently have {len(represented_chars)} characters.'
            })
        
        # Clear model cache
        clear_hindi_model_cache()
        
        training_record = HindiModelTraining.objects.create(
            epochs=30,
            batch_size=16,
            learning_rate=0.001,
            total_samples=total_samples
        )
        
        return JsonResponse({
            'success': True,
            'message': 'Hindi training session created. Run the training script to begin.',
            'training_id': training_record.id,
            'instructions': 'Run "python train_hindi_model.py" in your terminal to start training.'
        })
        
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error starting Hindi training: {str(e)}'
        })


@csrf_exempt
@require_http_methods(["POST"])
def reload_hindi_model(request):
    """Force reload the Hindi model cache"""
    try:
        clear_hindi_model_cache()
        return JsonResponse({
            'success': True,
            'message': 'Hindi model cache cleared. Next prediction will load the latest model.'
        })
    except Exception as e:
        return JsonResponse({
            'success': False,
            'message': f'Error reloading Hindi model: {str(e)}'
        })