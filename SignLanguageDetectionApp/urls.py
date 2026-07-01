"""
URL configuration for SignLanguageDetectionApp project.

The `urlpatterns` list routes URLs to views. For more information please see:
    https://docs.djangoproject.com/en/5.2/topics/http/urls/
Examples:
Function views
    1. Add an import:  from my_app import views
    2. Add a URL to urlpatterns:  path('', views.home, name='home')
Class-based views
    1. Add an import:  from other_app.views import Home
    2. Add a URL to urlpatterns:  path('', Home.as_view(), name='home')
Including another URLconf
    1. Import the include() function: from django.urls import include, path
    2. Add a URL to urlpatterns:  path('blog/', include('blog.urls'))
"""
from django.contrib import admin
from django.urls import path
from . import views
urlpatterns = [
    path('',views.index),
    path('home/',views.index),
    path('admin/',views.admin),
    path('user/',views.user),
    path('login/',views.login),
    path("predict/", views.predict_frame),
    path('viewUsers/',views.viewUsers),
    path('predict_sign/',views.predict_sign_final),
    path('predict_signAL/',views.predict_signAL),
    path('predict_gesture/', views.predict_gesture, name='predict_gesture'),
    path('predict_page_final/',views.predict_page_final),
    path('camera_page/', views.camera_page, name="camera"),
    path('predict/', views.predict_frame, name="predict"),
    path("generate_dataset/", views.generate_dataset),
    path('logout/',views.logout),
    path('UseridVali/',views.UseridVali),
    path('registerUser/',views.registerUser),
    path("upload-dataset/", views.upload_dataset, name="upload_dataset"),
    path("upload_dataset1/", views.upload_dataset1 ),
    path("dataset-report/", views.dataset_report, name="dataset_report"),
    path("load-phrase-images/", views.load_phrase_images, name="load_phrase_images"),
    path("translator/", views.translator_view, name="translator"),
    path("process_input/", views.process_input, name="process_input"),
    path("compose_msg1/",views.compose_msg1),
    path("compose_msg/",views.compose_msg),
    path("send_message/",views.send_message),
    path("text_to_signAl/",views.text_to_signAl),
    path("inbox/",views.inbox),
    path("sent_items/",views.sent_items),
    path("sign_to_text/",views.sign_to_text_page),
    path("sign_to_text_al/",views.sign_to_text_page_al),
    path("predict_sign_ajax/",views.predict_sign_ajax),
    path("view_msg/",views.view_msg),
    path("process_input_al/",views.process_input_al),
    path("dsgenerator/",views.dsgenerator),
    path("sign-to-text/",views.sign_to_text_page_al_msg),
    path("save_landmark/",views.save_landmark),
]
