from django.contrib import admin

# Register your models here.

from django.utils.html import format_html
from django.urls import reverse
from django.utils.safestring import mark_safe
from .models import DigitSample, ModelTraining, PredictionLog


@admin.register(DigitSample)
class DigitSampleAdmin(admin.ModelAdmin):
    list_display = ('id', 'label', 'image_preview', 'created_at', 'is_training_sample')
    list_filter = ('label', 'is_training_sample', 'created_at')
    search_fields = ('label',)
    ordering = ('-created_at',)
    list_per_page = 50
    
    fieldsets = (
        (None, {
            'fields': ('label', 'image', 'is_training_sample')
        }),
        ('Metadata', {
            'fields': ('created_at',),
            'classes': ('collapse',)
        }),
    )
    
    readonly_fields = ('created_at',)
    
    def image_preview(self, obj):
        if obj.image:
            return format_html(
                '<img src="{}" width="50" height="50" style="object-fit: contain;" />',
                obj.image.url
            )
        return "No Image"
    image_preview.short_description = "Preview"
    
    actions = ['mark_as_training', 'mark_as_non_training', 'delete_selected']
    
    def mark_as_training(self, request, queryset):
        updated = queryset.update(is_training_sample=True)
        self.message_user(request, f'{updated} samples marked as training samples.')
    mark_as_training.short_description = "Mark selected samples as training samples"
    
    def mark_as_non_training(self, request, queryset):
        updated = queryset.update(is_training_sample=False)
        self.message_user(request, f'{updated} samples marked as non-training samples.')
    mark_as_non_training.short_description = "Mark selected samples as non-training samples"


@admin.register(ModelTraining)
class ModelTrainingAdmin(admin.ModelAdmin):
    list_display = ('id', 'started_at', 'completed_at', 'status', 'epochs', 
                   'total_samples', 'final_accuracy_display', 'model_path')
    list_filter = ('completed_at', 'epochs', 'batch_size')
    search_fields = ('model_path',)
    ordering = ('-started_at',)
    
    fieldsets = (
        ('Training Session', {
            'fields': ('started_at', 'completed_at', 'total_samples')
        }),
        ('Hyperparameters', {
            'fields': ('epochs', 'batch_size', 'learning_rate')
        }),
        ('Results', {
            'fields': ('final_accuracy', 'model_path')
        }),
        ('History', {
            'fields': ('loss_history_display', 'accuracy_history_display'),
            'classes': ('collapse',)
        }),
    )
    
    readonly_fields = ('started_at', 'completed_at', 'total_samples', 
                      'loss_history_display', 'accuracy_history_display')
    
    def status(self, obj):
        if obj.completed_at:
            return format_html(
                '<span class="badge" style="background-color: green; color: white;">Completed</span>'
            )
        else:
            return format_html(
                '<span class="badge" style="background-color: orange; color: white;">In Progress</span>'
            )
    status.short_description = "Status"
    
    def final_accuracy_display(self, obj):
        if obj.final_accuracy is not None:
            color = 'green' if obj.final_accuracy >= 90 else 'orange' if obj.final_accuracy >= 70 else 'red'
            return format_html(
                '<span style="color: {}; font-weight: bold;">{:.2f}%</span>',
                color, obj.final_accuracy
            )
        return "N/A"
    final_accuracy_display.short_description = "Final Accuracy"
    
    def loss_history_display(self, obj):
        if obj.loss_history:
            history_str = ', '.join([f'{loss:.4f}' for loss in obj.loss_history[-5:]])  # Last 5 values
            return f"[...{history_str}]" if len(obj.loss_history) > 5 else f"[{history_str}]"
        return "No history available"
    loss_history_display.short_description = "Loss History (last 5)"
    
    def accuracy_history_display(self, obj):
        if obj.accuracy_history:
            history_str = ', '.join([f'{acc:.2f}%' for acc in obj.accuracy_history[-5:]])  # Last 5 values
            return f"[...{history_str}]" if len(obj.accuracy_history) > 5 else f"[{history_str}]"
        return "No history available"
    accuracy_history_display.short_description = "Accuracy History (last 5)"


@admin.register(PredictionLog)
class PredictionLogAdmin(admin.ModelAdmin):
    list_display = ('id', 'predicted_digit', 'confidence_display', 'image_preview', 'timestamp')
    list_filter = ('predicted_digit', 'timestamp')
    search_fields = ('predicted_digit',)
    ordering = ('-timestamp',)
    list_per_page = 100
    
    fieldsets = (
        ('Prediction', {
            'fields': ('predicted_digit', 'confidence', 'image')
        }),
        ('Metadata', {
            'fields': ('timestamp',),
            'classes': ('collapse',)
        }),
    )
    
    readonly_fields = ('timestamp',)
    
    def image_preview(self, obj):
        if obj.image:
            return format_html(
                '<img src="{}" width="40" height="40" style="object-fit: contain;" />',
                obj.image.url
            )
        return "No Image"
    image_preview.short_description = "Preview"
    
    def confidence_display(self, obj):
        color = 'green' if obj.confidence >= 80 else 'orange' if obj.confidence >= 50 else 'red'
        return format_html(
            '<span style="color: {}; font-weight: bold;">{:.1f}%</span>',
            color, obj.confidence
        )
    confidence_display.short_description = "Confidence"


# Custom admin site configuration
admin.site.site_header = "Digit Recognition Admin"
admin.site.site_title = "Digit Recognition Admin Portal"
admin.site.index_title = "Welcome to Digit Recognition Administration"