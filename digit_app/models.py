from django.db import models
from django.core.validators import MinValueValidator, MaxValueValidator
from django.db.models.signals import pre_delete
from django.dispatch import receiver
import os


# ==================== DIGIT RECOGNITION MODELS ====================

class DigitSample(models.Model):
    """Model to store handwritten digit samples"""
    label = models.IntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(9)],
        help_text="The digit label (0-9)"
    )
    image = models.ImageField(
        upload_to='digits/',
        help_text="The handwritten digit image"
    )
    created_at = models.DateTimeField(auto_now_add=True)
    is_training_sample = models.BooleanField(
        default=True,
        help_text="Whether this sample is used for training"
    )
    
    class Meta:
        ordering = ['-created_at']
    
    def __str__(self):
        return f"Digit {self.label} - {self.created_at.strftime('%Y-%m-%d %H:%M')}"


class ModelTraining(models.Model):
    """Model to track training sessions"""
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    epochs = models.IntegerField(default=10)
    batch_size = models.IntegerField(default=32)
    learning_rate = models.FloatField(default=0.001)
    final_accuracy = models.FloatField(null=True, blank=True)
    loss_history = models.JSONField(default=list, blank=True)
    accuracy_history = models.JSONField(default=list, blank=True)
    model_path = models.CharField(max_length=255, blank=True)
    total_samples = models.IntegerField(default=0)
    
    class Meta:
        ordering = ['-started_at']
    
    def __str__(self):
        status = "Completed" if self.completed_at else "In Progress"
        return f"Training Session {self.id} - {status}"


class PredictionLog(models.Model):
    """Model to log predictions for analysis"""
    predicted_digit = models.IntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(9)]
    )
    confidence = models.FloatField()
    image = models.ImageField(upload_to='predictions/')
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-timestamp']
    
    def __str__(self):
        return f"Predicted: {self.predicted_digit} ({self.confidence:.2f}%) - {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


class ModelComparison(models.Model):
    """Model to store algorithm comparison results"""
    timestamp = models.DateTimeField(auto_now_add=True)
    best_model = models.CharField(max_length=100)
    results_json = models.JSONField(default=dict)
    train_samples = models.IntegerField(default=0)
    test_samples = models.IntegerField(default=0)
    visualization_path = models.CharField(max_length=255, blank=True)
    
    class Meta:
        ordering = ['-timestamp']
    
    def __str__(self):
        return f"Comparison {self.id} - Best: {self.best_model} ({self.timestamp.strftime('%Y-%m-%d %H:%M')})"


# ==================== HINDI CHARACTER RECOGNITION MODELS ====================

class HindiCharacterSample(models.Model):
    """Model to store handwritten Hindi character samples"""
    label = models.IntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(35)],
        help_text="The character label (0-35 for 36 consonants)"
    )
    character = models.CharField(
        max_length=5,
        help_text="The actual Hindi character (e.g., क, ख, ग)"
    )
    image = models.ImageField(
        upload_to='hindi_characters/',
        help_text="The handwritten Hindi character image"
    )
    created_at = models.DateTimeField(auto_now_add=True)
    is_training_sample = models.BooleanField(
        default=True,
        help_text="Whether this sample is used for training"
    )
    
    class Meta:
        ordering = ['-created_at']
        verbose_name = "Hindi Character Sample"
        verbose_name_plural = "Hindi Character Samples"
    
    def __str__(self):
        return f"Character {self.character} (idx:{self.label}) - {self.created_at.strftime('%Y-%m-%d %H:%M')}"


class HindiModelTraining(models.Model):
    """Model to track Hindi character training sessions"""
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    epochs = models.IntegerField(default=40)
    batch_size = models.IntegerField(default=16)
    learning_rate = models.FloatField(default=0.001)
    final_accuracy = models.FloatField(null=True, blank=True)
    loss_history = models.JSONField(default=list, blank=True)
    accuracy_history = models.JSONField(default=list, blank=True)
    model_path = models.CharField(max_length=255, blank=True)
    total_samples = models.IntegerField(default=0)
    
    class Meta:
        ordering = ['-started_at']
        verbose_name = "Hindi Model Training"
        verbose_name_plural = "Hindi Model Training Sessions"
    
    def __str__(self):
        status = "Completed" if self.completed_at else "In Progress"
        return f"Hindi Training Session {self.id} - {status}"


class HindiPredictionLog(models.Model):
    """Model to log Hindi character predictions"""
    predicted_character = models.CharField(max_length=5)
    predicted_label = models.IntegerField(
        validators=[MinValueValidator(0), MaxValueValidator(35)]
    )
    confidence = models.FloatField()
    image = models.ImageField(upload_to='hindi_predictions/')
    timestamp = models.DateTimeField(auto_now_add=True)
    
    class Meta:
        ordering = ['-timestamp']
        verbose_name = "Hindi Prediction Log"
        verbose_name_plural = "Hindi Prediction Logs"
    
    def __str__(self):
        return f"Predicted: {self.predicted_character} ({self.confidence:.2f}%) - {self.timestamp.strftime('%Y-%m-%d %H:%M')}"


# ==================== SIGNAL HANDLERS FOR FILE CLEANUP ====================

@receiver(pre_delete, sender=DigitSample)
def delete_digit_sample_image(sender, instance, **kwargs):
    """Delete image file when DigitSample is deleted"""
    if instance.image:
        if os.path.isfile(instance.image.path):
            os.remove(instance.image.path)


@receiver(pre_delete, sender=HindiCharacterSample)
def delete_hindi_sample_image(sender, instance, **kwargs):
    """Delete image file when HindiCharacterSample is deleted"""
    if instance.image:
        if os.path.isfile(instance.image.path):
            os.remove(instance.image.path)


@receiver(pre_delete, sender=PredictionLog)
def delete_prediction_log_image(sender, instance, **kwargs):
    """Delete image file when PredictionLog is deleted"""
    if instance.image:
        if os.path.isfile(instance.image.path):
            os.remove(instance.image.path)


@receiver(pre_delete, sender=HindiPredictionLog)
def delete_hindi_prediction_log_image(sender, instance, **kwargs):
    """Delete image file when HindiPredictionLog is deleted"""
    if instance.image:
        if os.path.isfile(instance.image.path):
            os.remove(instance.image.path)