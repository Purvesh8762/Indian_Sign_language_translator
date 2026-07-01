from django.http import HttpResponse
from  django.shortcuts import render,redirect
from . import models
from django.http import JsonResponse
from django.core.files.storage import FileSystemStorage
from datetime import date
import cv2
import base64
import numpy as np 
import pickle 
from django.http import JsonResponse 
from django.conf import settings
import os
import json
import time
from . import PredictionFromImg
from django.contrib import messages
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from . import predictor
import mediapipe as mp
import pandas as pd
RAW_DATASET_PATH = os.path.join(settings.BASE_DIR, "static/dataset/raw")
PROCESSED_DATASET_PATH = "static/dataset/processed"
PROCESSED_PATH = os.path.join(settings.BASE_DIR, "static/dataset/processed")
SIGNS_PATH = "C:/django-setup/sign_language_env/Scripts/SignLanguageDetectionApp/static/signs/"
dirpath="C:/django-setup/sign_language_env/Scripts/SignLanguageDetectionApp/"


background = None
accumulated_weight = 0.5

ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350
"""
ROI_top = 50
ROI_bottom = 400
ROI_right = 50
ROI_left = 550
"""
# Labels
 
# Load model once
MODEL_PATH = os.path.join(os.getcwd(), "static/models", "isl_landmark_model.h5")

print(MODEL_PATH)
#model = keras.models.load_model(MODEL_PATH)

background = None
accumulated_weight = 0.5

ROI_top = 100
ROI_bottom = 300
ROI_right = 150
ROI_left = 350
MODEL_PATH1 = os.path.join(os.getcwd(), "static/models", "sign_language_model.h5")
#odel = tf.keras.models.load_model(MODEL_PATH1)

dataset_path = r"C:\django-setup\sign_language_env\Scripts\SignLanguageDetectionApp\static\dataset\processed"

labels = sorted([
    folder for folder in os.listdir(dataset_path)
    if os.path.isdir(os.path.join(dataset_path, folder))
])

def sign_to_text_page(request):

    return render(request,"sign_to_text.html")
def predict_page_final(request):
    return render(request,"takeinput.html")
def predict_sign_ajax(request):

    if request.method == "POST":

        img = request.FILES["image"]

        save_path = os.path.join(settings.BASE_DIR,
        "static/frames", img.name)

        with open(save_path,"wb+") as f:

            for chunk in img.chunks():
                f.write(chunk)

        # ======================
        # CALL YOUR MODEL HERE
        # ======================
        save_dir = r"C:\django-setup\sign_language_env\Scripts\SignLanguageDetectionApp\static\frames/"+ img.name

        label = PredictionFromImg.predict_sign(save_dir)

        image_url = "/static/frames/" + img.name
        
        return JsonResponse({
            "label":label,
            "image_url":image_url
        })
def predict_sign_final(request):

    if request.method == "POST":

        data = json.loads(request.body)

        image_data = data['image'].split(",")[1]

        # Decode base64 image
        img_bytes = base64.b64decode(image_data)
        npimg = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        # Resize to model input size
        frame = cv2.resize(frame, (200,200))

        save_dir = r"C:\django-setup\sign_language_env\Scripts\SignLanguageDetectionApp\static\captured"

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        image_path = os.path.join(save_dir, "frame.png")

        # Save captured frame
        cv2.imwrite(image_path, frame)

        # Predict
        predicted_label = PredictionFromImg.predict_sign(image_path)

        return JsonResponse({
            "prediction": predicted_label
        })
def predict_sign_final_mobnet(request):
    if request.method == "POST":

        data = json.loads(request.body)
        image_data = data['image'].split(",")[1]

        # Decode image
        img_bytes = base64.b64decode(image_data)
        npimg = np.frombuffer(img_bytes, np.uint8) #base64 to bytes
        frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR) 

        Resize
        frame = cv2.resize(frame, (224,224))

        # Folder to save captured images
        save_dir = r"C:\django-setup\sign_language_env\Scripts\SignLanguageDetectionApp\static\captured"

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # Unique filename
        filename = str("frame.png")
        image_path = os.path.join(save_dir, filename)
        print(image_path)
        # Save image
        cv2.imwrite(image_path, frame)

        #  Call your prediction function
        predicted_label = PredictionFromImg.predict_sign(image_path) #function for prediction

        return JsonResponse({"prediction": predicted_label})
def predict_sign_final1(request):# 

    if request.method == "POST":

        data = json.loads(request.body)

        image_data = data['image'].s3lit(",")[1]

        img = base64.b64decode(image_data)

        npimg = np.frombuffer(img,np.uint8)

        frame = cv2.imdecode(npimg,cv2.IMREAD_COLOR) 

        frame = cv2.resize(frame,(224,224))

        frame = frame/255.0

        frame = np.reshape(frame,(1,224,224,3))

        prediction = model.predict(frame)
        print(prediction)
        predicted_label = labels[np.argmax(prediction)]

        return JsonResponse({"prediction":predicted_label})
def cal_accum_avg(frame, accumulated_weight):
    global background

    if background is None:
        background = frame.copy().astype("float")
        return

    cv2.accumulateWeighted(frame, background, accumulated_weight)


def segment_hand(frame, threshold=25):
    global background

    diff = cv2.absdiff(background.astype("uint8"), frame)

    _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    contours, hierarchy = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None
    else:
        hand_segment_max_cont = max(contours, key=cv2.contourArea)
        return (thresholded, hand_segment_max_cont)


def predict_gesture(request):

    cam = cv2.VideoCapture(0)

    num_frames = 0 

    while True:

        ret, frame = cam.read()

        frame = cv2.flip(frame, 1)

        frame_copy = frame.copy()

        roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]

        gray_frame = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray_frame = cv2.GaussianBlur(gray_frame, (9, 9), 0)

        if num_frames < 70:

            cal_accum_avg(gray_frame, accumulated_weight)

            cv2.putText(
                frame_copy,
                "FETCHING BACKGROUND...PLEASE WAIT",
                (80, 400),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2
            )

        else:

            hand = segment_hand(gray_frame)

            if hand is not None:

                thresholded, hand_segment = hand

                cv2.drawContours(
                    frame_copy,
                    [hand_segment + (ROI_right, ROI_top)],
                    -1,
                    (255, 0, 0),
                    1
                )

                cv2.imshow("Thresholded Hand Image", thresholded)

                thresholded = cv2.resize(thresholded, (64, 64))
                thresholded = cv2.cvtColor(thresholded, cv2.COLOR_GRAY2RGB)

                thresholded = np.reshape(
                    thresholded,
                    (1, thresholded.shape[0], thresholded.shape[1], 3)
                )

                pred = model.predict(thresholded)

                gesture = labels[np.argmax(pred)]

                cv2.putText(
                    frame_copy,
                    gesture,
                    (170, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

        cv2.rectangle(
            frame_copy,
            (ROI_left, ROI_top),
            (ROI_right, ROI_bottom),
            (255, 128, 0),
            3
        )

        cv2.imshow("Sign Detection", frame_copy)

        num_frames += 1

        k = cv2.waitKey(1) & 0xFF

        if k == 27:
            break

    cam.release()
    cv2.destroyAllWindows()

    return JsonResponse({"status": "Prediction completed"})
def predict_frame(request):

    if request.method == "POST":

        frame_data = request.POST.get("frame")

        if frame_data is None:
            return JsonResponse({"prediction": "No frame"})

        try:

            frame_data = frame_data.split(",")[1]

            img_bytes = base64.b64decode(frame_data)

            np_arr = np.frombuffer(img_bytes, np.uint8)

            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            result = predictor.predict_gesture(frame)

            return JsonResponse({"prediction": result})

        except Exception as e:
            return JsonResponse({"prediction": str(e)})

    return JsonResponse({"prediction": "Invalid request"})
def cal_accum_avg(frame, accumulated_weight):
    global background

    if background is None:
        background = frame.copy().astype("float")
        return

    cv2.accumulateWeighted(frame, background, accumulated_weight)


def segment_hand(frame, threshold=25):
    global background

    diff = cv2.absdiff(background.astype("uint8"), frame)

    _, thresholded = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) == 0:
        return None
    else:
        hand_segment = max(contours, key=cv2.contourArea)
        return (thresholded, hand_segment)


def generate_dataset(request):

    gesture_name = request.GET.get("gesture", "test")

    train_path = f"E:\\2025-2026\\sign_language/train/{gesture_name}/"
    test_path = f"E:\\2025-2026\\sign_language/test/{gesture_name}/"

    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_path, exist_ok=True)

    cam = cv2.VideoCapture(0)

    num_frames = 0
    num_imgs_taken = 0

    while True:

        ret, frame = cam.read()

        frame = cv2.flip(frame, 1)

        frame_copy = frame.copy()

        roi = frame[ROI_top:ROI_bottom, ROI_right:ROI_left]
        #gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

        gray = cv2.GaussianBlur(gray, (9, 9), 0)

        if num_frames < 60:

            cal_accum_avg(gray, accumulated_weight)

            cv2.putText(
                frame_copy,
                "FETCHING BACKGROUND...",
                (80, 400),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        elif num_frames <= 300:

            hand = segment_hand(gray)

            cv2.putText(
                frame_copy,
                "Adjust hand",
                (200, 400),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            if hand is not None:

                thresholded, hand_segment = hand

                cv2.drawContours(
                    frame_copy,
                    [hand_segment + (ROI_right, ROI_top)],
                    -1,
                    (255, 0, 0),
                    1
                )

                cv2.imshow("Thresholded Hand Image", thresholded)

        else:

            hand = segment_hand(gray)

            if hand is not None:

                thresholded, hand_segment = hand

                cv2.drawContours(
                    frame_copy,
                    [hand_segment + (ROI_right, ROI_top)],
                    -1,
                    (255, 0, 0),
                    1
                )

                if num_imgs_taken <= 300:

                    cv2.imwrite(
                        train_path + str(num_imgs_taken) + ".jpg",
                        thresholded
                    )

                    cv2.imwrite(
                        test_path + str(num_imgs_taken) + ".jpg",
                        thresholded
                    )

                else:
                    break

                num_imgs_taken += 1

                cv2.imshow("Thresholded Hand Image", thresholded)

        cv2.rectangle(
            frame_copy,
            (ROI_left, ROI_top),
            (ROI_right, ROI_bottom),
            (255, 128, 0),
            3
        )

        cv2.imshow("Sign Detection", frame_copy)

        num_frames += 1

        k = cv2.waitKey(1) & 0xFF

        if k == 27:
            break

    cam.release()

    cv2.destroyAllWindows()

    return JsonResponse({"status": "Dataset generated"})

def translator_view(request):
    phrases = os.listdir(PROCESSED_PATH)
    return render(request, "translator.html", {"phrases": phrases})

def camera_page(request):

    return render(request, "camera.html")
def prediction_page11(request):
    predictor.background = None
    return render(request, "prediction.html") 

def prediction_page(request):
    return render(request, "prediction.html")

def predict_frame111(request):

    print("in predictfbeofe form")

    if request.method == "POST":

        print("in predictf")

        frame_data = request.POST.get("frame")

        if frame_data is None:
            print("no frame")
            return JsonResponse({"prediction": "No frame received"})

        try:

            frame_data = frame_data.split(",")[1]

            img_bytes = base64.b64decode(frame_data)

            np_arr = np.frombuffer(img_bytes, np.uint8)

            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            filename = f"frame_{int(time.time())}.jpg"
            # Save frame to static/frames
            frame_path = os.path.join(settings.BASE_DIR, "static", "frames", filename)

            #cv2.imwrite(frame_path, frame)

            phrase = predictor.predict_gesture(frame)

            print("Prediction:", phrase)

            return JsonResponse({"prediction": phrase})

        except Exception as e:

            print(str(e))

            return JsonResponse({"prediction": "Error", "message": str(e)})

    return JsonResponse({"prediction": "Invalid request"})
def predict_frame2(request):
    print("in predictfbeofe form")
    if request.method == "POST":
        print("in predictf")
        frame_data = request.POST.get("frame")

        # Check if frame received
        if frame_data is None:
            print("no frame")
            return JsonResponse({"prediction": "No frame received"})

        try:

            frame_data = frame_data.split(",")[1]

            img_bytes = base64.b64decode(frame_data)

            np_arr = np.frombuffer(img_bytes, np.uint8)

            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            phrase = predictor.predict_gesture(frame)
            print(phrase)
            return JsonResponse({"prediction": phrase})

        except Exception as e:
            print(str(e))
            return JsonResponse({"prediction": "Error", "message": str(e)})

    return JsonResponse({"prediction": "Invalid request"})
def predict_frame1(request):

    if request.method == "POST":

        data = request.POST.get("image")

        format, imgstr = data.split(';base64,')
        img = base64.b64decode(imgstr)

        nparr = np.frombuffer(img, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        phrase = predictor.predict_gesture(frame)

        return JsonResponse({
            "prediction": phrase
        })
def process_input(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request"}, status=400)

    text = request.POST.get("text", "").strip()
    print("in preprocess")
    print(text)
    """
    # 🎤 Audio to text (optional)
    if not text and "audio" in request.FILES:
        recognizer = sr.Recognizer()
        audio_file = request.FILES["audio"]

        with sr.AudioFile(audio_file) as source:
            audio = recognizer.record(source)
            try:
                text = recognizer.recognize_google(audio)
            except:
                return JsonResponse({"error": "Speech recognition failed"}, status=400)

    if not text:
        return JsonResponse({"error": "No input provided"}, status=400)
    """
    # Available phrases = dataset folders
    available_phrases = [
        d for d in os.listdir(PROCESSED_PATH)
        if os.path.isdir(os.path.join(PROCESSED_PATH, d))
    ]

    extracted = extract_phrases(text, available_phrases)
    print(extracted)
    phrase_images = {}
    sign_images = []

    for phrase in extracted:
        img_path = get_phrase_image(phrase)
        if img_path:
            sign_images.append(img_path)
    print(sign_images)
    #images_to_video(sign_images,SIGNS_PATH+"/sentence_sign.mp4")
    return JsonResponse({
        "input_text": text,
        "phrases": extracted,
        "images": sign_images
    })
    """
    for phrase in extracted:
        phrase_dir = os.path.join(PROCESSED_PATH, phrase)

        if not os.path.exists(phrase_dir):
            continue

        imgs = sorted([
            f"/static/dataset/processed/{phrase}/{img}"
            for img in os.listdir(phrase_dir)
            if img.lower().endswith((".jpg", ".png"))
        ])

        phrase_images[phrase] = imgs

    return JsonResponse({
        "input_text": text,
        "phrases": extracted,
        "signs": phrase_images
    })
    """
def images_to_video(phrase_images, output_path="sentence_sign.mp4", fps=1):
    """
    phrase_images: list of image paths in the order of the sentence
    output_path: video output file
    fps: frames per second (adjust speed)
    """
    if not phrase_images:
        print("No images to create video.")
        return
    print("=============================")
    print( dirpath+phrase_images[0])
    # Read the first image to get dimensions
    first_frame = cv2.imread( dirpath+phrase_images[0] )

    height, width, layers = first_frame.shape

    # Define the video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or 'XVID'
    video = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for img_path in phrase_images:
        img = cv2.imread(dirpath+img_path)
        if img.shape[0] != height or img.shape[1] != width:
            # Resize all images to match first frame
            img = cv2.resize(img, (width, height))
        video.write(img)

    video.release()
    print(f"Video saved to {output_path}")
def get_phrase_image(phrase):
    phrase_dir = os.path.join(PROCESSED_PATH, phrase)
    if not os.path.exists(phrase_dir):
        return None

    # Get all image files
    images = sorted([
        f"/static/dataset/processed/{phrase}/{img}"
        for img in os.listdir(phrase_dir)
        if img.lower().endswith((".jpg", ".png"))
    ])

    # Return only the first image (representative)
    return images[0] if images else None
def extract_phrases(sentence, available_phrases):
    sentence = sentence.lower()
    used = []
    result = []

    for phrase in sorted(available_phrases, key=len, reverse=True):
        human = phrase.replace("_", " ")
        if human in sentence:
            result.append(phrase)
            sentence = sentence.replace(human, "")
            used.append(phrase)

    for word in sentence.split():
        if word in available_phrases and word not in used:
            result.append(word)

    return result
def index(request): 
    return render(request, "index.html")
def upload_dataset1(request): 
    """
    Load phrase list from dataset/processed folders
    """
    phrases = [] 
    if os.path.exists(RAW_DATASET_PATH):
        phrases = sorted([d.replace('_', ' ')            
            for d in os.listdir(RAW_DATASET_PATH)
            if os.path.isdir(os.path.join(RAW_DATASET_PATH, d))
        ])
    print(phrases)
    return render(request, "upload_dataset.html", {
        "phrases": phrases
    }) 
def admin(request):
    data= models.getUsers()
    return render(request, "admin.html", {
        "list": data
    })
def viewUsers(request):
    data= models.getUsers()
    return render(request, "viewUsers.html",{"list":data})
def user(request):
    userid=request.session["userid"] 
    phrases = os.listdir(PROCESSED_PATH)
    return render(request, "user.html", {"phrases": phrases})
     
def login(request):
    if request.method == 'POST':
        userid=request.POST.get("userid") 
        pass1=request.POST.get("pass") 
        print("userid")
        print(userid)
        print(pass1)
        val=models.login(userid,pass1)
        print("in login="+str(val) )
        if len(val)> 0 :
            request.session["user"]={"userid":val[0][0],"utype":val[0][3],"username":val[0][2]}    
            request.session["userid"]=val[0][0] 
            request.session["utype"]=val[0][3]
            request.session["username"]=val[0][2]
            request.session["emailid"]=val[0][5]
            photo=models.getUserPhoto(val[0][0],val[0][3])
            request.session["photo"]=photo 
           # decide redirect based on role
            if val[0][3] == "admin":
                redirect_url = "/admin/" 
            else:
                redirect_url = "/user/"
            print("redirect")
            print(redirect_url)
            return JsonResponse({
                "status": "success",
                "redirect": redirect_url
            })

        else:
            return JsonResponse({
                "status": "error",
                "message": "Authentication Failed!!"
            })

    return JsonResponse({"status": "invalid"})
def logout(request):
    del request.session["user"]   
    return render(request, "index.html" )
def UseridVali(request):
    msg= models.checkUserid(request.GET.get("userid")) 
    color1="green"
    if msg=='NA':
        msg="Userid is available.."   
    else:
        color1="red"
        msg="Userid is Not available, Please try another.."
    print("color="+color1)    
    return render(request, "useridvali.html",{"msg":msg,"color":color1})
def registerUser(request):
    if request.method == "POST":
        userid = request.POST.get("userid")
        usernm = request.POST.get("usernm")
        usertype = "user"   
        tbl="userdetails"
        userstatus = "active"
          
        mobileno = request.POST.get("mobileno")
        emailid = request.POST.get("emailid")
         
        pswd = request.POST.get("pswd")
        
        
        # Upload photo
        photo = "NA"
        if "photo" in request.FILES:
            photo = models.handle_uploaded_photo(
                request.FILES["photo"], userid
            )
        # Upload Proof
        proof = "NA"
        if "file_proof" in request.FILES:
            proof = models.handle_uploaded_photo1(
                request.FILES["file_proof"], userid
            )

        models.insertUserDetails(
            userid, usernm, usertype,  
            mobileno, emailid,  
            userstatus, photo, tbl,pswd
        )

        return JsonResponse({
            "status": "success",
            "message": "You are Registered Successfully.."
        })

    return JsonResponse({
        "status": "error",
        "message": "Invalid request"
    })
def upload_dataset(request):
    if request.method == "POST":
        phrase = request.POST.get("phrase")
        new_phrase = request.POST.get("new_phrase", "").strip()
        images = request.FILES.getlist("images")
        
        # Decide phrase name
        if phrase == "other":
            phrase_name = new_phrase.lower().replace(" ", "_")
        else:
            phrase_name = phrase

        if not phrase_name or not images:
            return JsonResponse({"message": "Invalid data"}, status=400)

        phrase_dir = os.path.join(RAW_DATASET_PATH, phrase_name)
        phrase_dir1 = os.path.join(PROCESSED_DATASET_PATH, phrase_name)
        os.makedirs(phrase_dir, exist_ok=True)
        os.makedirs(phrase_dir1, exist_ok=True)
        for img in images:
            img_path = os.path.join(phrase_dir, img.name)
            img_path1 = os.path.join(phrase_dir1, img.name)
            with open(img_path, "wb+") as f:
                for chunk in img.chunks():
                    f.write(chunk)
            with open(img_path1, "wb+") as f:
                for chunk in img.chunks():
                    f.write(chunk)

            # Optional preprocessing on upload
            models.preprocess_on_upload(img_path)
            models.preprocess_on_upload(img_path1)

        return JsonResponse({
            "message": f"{len(images)} images uploaded under '{phrase_name}'"
        })

    return JsonResponse({"message": "Invalid request"}, status=405)
def dataset_report(request):
    phrases = sorted([
        d for d in os.listdir(PROCESSED_DATASET_PATH)
        if os.path.isdir(os.path.join(PROCESSED_DATASET_PATH, d))
    ])
    return render(request, "dataset_report.html", {
        "phrases": phrases
    })
def load_phrase_images(request):
    phrase = request.GET.get("phrase")

    phrase_dir = os.path.join(PROCESSED_DATASET_PATH, phrase)
    if not os.path.exists(phrase_dir):
        return JsonResponse({"images": []})

    images = [
        f"/static/dataset/processed/{phrase}/{img}"
        for img in os.listdir(phrase_dir)
        if img.lower().endswith((".jpg", ".png", ".jpeg"))
    ]

    return JsonResponse({"images": images})

def compose_msg(request):

    
    users = models.getUsers1()

    return render(request,"compose_msg.html",{"users":users})
def inbox(request):

    uid = request.session["userid"]

    data = models.get_inbox(uid)

    return render(request,"inbox.html",{"data":data})
def sent_items(request):

    uid = request.session["userid"]

    data = models.get_sent_items(uid)

    return render(request,"sent_items.html",{"data":data})
def view_msg(request):
    msg_id = request.GET.get("msg_id")
    data = models.get_message(msg_id)

    text = data[4]
    words = text.split()

    result = []

    for word in words:
        word_images = []

        # Try full word folder first
        folder_path = os.path.join(DATASET_PATH, word.lower())

        if os.path.exists(folder_path):
            imgs = sorted(os.listdir(folder_path))
            for img in imgs:
                word_images.append(f"/static/dataset/Indian/{word.lower()}/{img}")

        else:
            # fallback to character-wise
            for ch in word:
                if ch.isalnum():
                    folder = ch.upper()
                    img_folder = os.path.join(DATASET_PATH, folder)

                    if os.path.exists(img_folder):
                        imgs = sorted(os.listdir(img_folder))
                        if imgs:
                            word_images.append(
                                f"/static/dataset/Indian/{folder}/{imgs[0]}"
                            )

        result.append({
            "word": word,
            "images": word_images
        })

    return render(request, "view_msg.html", {
        "data": data,
        "words_data": result
    })
def view_msg1(request):
    msg_id=request.GET.get("msg_id")
    data = models.get_message(msg_id)
    images = []
 

    if data and data[5]:
        images = data[5].split(",")

    return render(request,"view_msg.html",{
        "data":data,
        "images":images
    })
     
def send_message(request):

    if request.method == "POST":

        receiver = request.POST["receiver"]
        subject = request.POST["subject"]
        text = request.POST["text"]
        msg_type = request.POST["msg_type"]

        sender = request.session["userid"]

        available_phrases = [
            d for d in os.listdir(PROCESSED_PATH)
            if os.path.isdir(os.path.join(PROCESSED_PATH, d))
        ]

        extracted = extract_phrases(text, available_phrases)

        sign_images = []

        for phrase in extracted:

            img_path = get_phrase_image(phrase)

            if img_path:
                sign_images.append(img_path)

        image_paths = ",".join(sign_images)

        models.insert_message(sender,receiver,subject,text,image_paths,msg_type)

        messages.success(request,"Message Sent")

        return redirect("/sent_items/")
def text_to_signAl(request):
    userid=request.session["userid"] 
    path=os.path.join(settings.BASE_DIR, "static/dataset/Indian")
    signs = os.listdir(path)
    signs = sorted(os.listdir(path))
    return render(request, "text_to_signAL.html", {"signs": signs}) 
DATASET_PATH = r"C:\django-setup\sign_language_env\Scripts\SignLanguageDetectionApp\static\dataset\Indian"

def process_input_al(request):
    if request.method != "POST":
        return JsonResponse({"error": "Invalid request"}, status=400)

    text = request.POST.get("text", "").strip().lower()

    if not text:
        return JsonResponse({"error": "No input provided"}, status=400)

    words = text.split()

    result = []

    for word in words:
        char_images = []

        for ch in word:
            if ch.isalnum():  # only letters & numbers
                folder = ch.upper()  # A-Z or 0-9
                img_folder = os.path.join(DATASET_PATH, folder)

                if os.path.exists(img_folder):
                    images = sorted(os.listdir(img_folder))
                    if images:
                        img_path = f"/static/dataset/Indian/{folder}/{images[0]}"
                        char_images.append(img_path)

        result.append({
            "word": word,
            "images": char_images
        })
    print(result)
    return JsonResponse({
        "input_text": text,
        "words": result
    })
def dsgenerator(request):
    return render(request,"signToTextDS.html")
DATASET_DIR = os.path.join(settings.BASE_DIR, "static/dataset/csv")

# Create folder if not exists
os.makedirs(DATASET_DIR, exist_ok=True)


def save_landmark(request):

    if request.method == "POST":

        data = json.loads(request.body)

        row = data.get("landmarks", [])
        label = data.get("label", "").strip()

        if not row or not label:
            return JsonResponse({"status": "error"})

        # =========================
        # FILE PER LABEL
        # =========================
        file_path = os.path.join(DATASET_DIR, f"{label}.csv")

        # Append label
        row.append(label)

        # =========================
        # ✅ NEW COLUMN STRUCTURE (126 FEATURES)
        # =========================
        columns = (
            # Hand 1
            [f"h1_x{i}" for i in range(21)] +
            [f"h1_y{i}" for i in range(21)] +
            [f"h1_z{i}" for i in range(21)] +

            # Hand 2
            [f"h2_x{i}" for i in range(21)] +
            [f"h2_y{i}" for i in range(21)] +
            [f"h2_z{i}" for i in range(21)] +

            ["label"]
        )

        # =========================
        # SAVE DATA
        # =========================
        if os.path.exists(file_path):

            df = pd.read_csv(file_path)

            # ⚠️ Prevent mismatch
            if len(row) != len(df.columns):
                return JsonResponse({
                    "status": "skipped_bad_row",
                    "expected": len(df.columns),
                    "got": len(row)
                })

            df.loc[len(df)] = row

        else:
            # Create new file with correct columns
            if len(row) != len(columns):
                return JsonResponse({
                    "status": "column_mismatch",
                    "expected": len(columns),
                    "got": len(row)
                })

            df = pd.DataFrame([row], columns=columns)

        df.to_csv(file_path, index=False)

        return JsonResponse({
            "status": "saved",
            "label": label,
            "count": len(df)
        })

    return JsonResponse({"error": "Invalid request"})

path3=os.path.join(settings.BASE_DIR, "static/models/rf_model.pkl")
 
# =========================
# LOAD MODEL
# =========================
model_p = pickle.load(open(path3, "rb"))

# =========================
# MEDIAPIPE INIT
# =========================
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# =========================
# PREDICTION FUNCTION
# =========================
last_preds = []
def predict_signAL(request):
    global last_preds

    if request.method == "POST":
        try:
            data = json.loads(request.body)

            row = data.get("landmarks", [])

            # ✅ FIXED FEATURE SIZE
            if not row or len(row) != 126:
                return JsonResponse({
                    "prediction": "Invalid",
                    "confidence": 0.0
                })

            # =========================
            # PREDICT
            # =========================
            prediction = model_p.predict([row])[0]
            probs = model_p.predict_proba([row])[0]
            confidence = float(np.max(probs))

            # =========================
            # CONFIDENCE FILTER
            # =========================
            if confidence < 0.59:
                return JsonResponse({
                    "prediction": "Low Confidence",
                    "confidence": confidence
                })

            # =========================
            # STABILITY BUFFER
            # =========================
            last_preds.append(prediction)

            if len(last_preds) > 5:
                last_preds.pop(0)

            # Majority voting
            final_prediction = max(set(last_preds), key=last_preds.count)

            return JsonResponse({
                "prediction": final_prediction,
                "confidence": confidence
            })

        except Exception as e:
            print("Error:", e)

            return JsonResponse({
                "prediction": "Error",
                "confidence": 0.0
            })

    return JsonResponse({"error": "Invalid request"})
def compose_msg1(request):
    detected_text = request.GET.get("detected_text", "")
    print(detected_text)
    users = models.getUsers1()
     
    return render(request,"compose_msg.html",{"users":users, "detected_text": detected_text})
def sign_to_text_page_al(request):
    path=os.path.join(settings.BASE_DIR, "static/dataset/gesture")
    signs = sorted(os.listdir(path))  # A.jpg, B.jpg, etc.

    data = []
    for sign in signs:
        name = os.path.splitext(sign)[0]  # Extract 'A' from 'A.jpg'
        img_path = f"../static/dataset/gesture/{sign}"  # relative to static folder

        data.append({
            "name": name,
            "image": img_path
        })
    return render(request,"signToTextAl.html",{"data": data})
def sign_to_text_page_al_msg(request):
    path=os.path.join(settings.BASE_DIR, "static/dataset/gesture")
    signs = sorted(os.listdir(path))  # A.jpg, B.jpg, etc.

    data = []
    for sign in signs:
        name = os.path.splitext(sign)[0]  # Extract 'A' from 'A.jpg'
        img_path = f"../static/dataset/gesture/{sign}"  # relative to static folder

        data.append({
            "name": name,
            "image": img_path
        })
    return render(request,"signToTextAlMsg.html",{"data": data})
