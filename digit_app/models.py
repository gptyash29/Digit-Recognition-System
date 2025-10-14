from django.db import models

# Create your models here.

from django.core.validators import MinValueValidator, MaxValueValidator
import os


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
    
    def delete(self, *args, **kwargs):
        # Delete the image file when the model instance is deleted
        if self.image:
            if os.path.isfile(self.image.path):
                os.remove(self.image.path)
        super().delete(*args, **kwargs)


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