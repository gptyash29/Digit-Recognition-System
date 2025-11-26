from django.urls import path
from . import views

app_name = 'digit_app'

urlpatterns = [
    path('', views.home, name='home'),
    path('collect/', views.collect_data, name='collect_data'),
    path('predict/', views.predict_digit, name='predict_digit'),
    path('dataset/', views.view_dataset, name='view_dataset'),
    path('training/', views.training_status, name='training_status'),
    path('hindi/collect/', views.hindi_collect_data, name='hindi_collect'),
    path('hindi/predict/', views.hindi_predict, name='hindi_predict'),
    path('api/hindi/save/', views.save_hindi_sample, name='save_hindi_sample'),
    path('api/hindi/predict/', views.predict_hindi_character, name='predict_hindi_character'),
    
    # API endpoints
    path('api/save-digit/', views.save_digit_sample, name='save_digit_sample'),
    path('api/predict/', views.predict_drawn_digit, name='predict_drawn_digit'),
    path('api/dataset-stats/', views.dataset_stats, name='dataset_stats'),
    path('api/start-training/', views.start_training, name='start_training'),

    # Delete endpoints - ADD THESE
    path('api/delete-sample/<int:sample_id>/', views.delete_sample, name='delete_sample'),
    path('api/clear-dataset/', views.clear_dataset, name='clear_dataset'),

]

