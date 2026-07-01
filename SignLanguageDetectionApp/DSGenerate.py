import os
import zipfile
import shutil

# Path to the folder containing zip files
base_path = r"E:\2025-2026\Indian sign Language-Real-life Words\Indian sign Language-Real-life Words\New folder"

# Iterate through each zip file in the folder
for item in os.listdir(base_path):
    if item.endswith(".zip"):
        zip_path = os.path.join(base_path, item)
        class_name = os.path.splitext(item)[0]  # Name of the class folder
        class_folder = os.path.join(base_path, class_name)
        
        # Create folder for class if it doesn't exist
        os.makedirs(class_folder, exist_ok=True)
        
        # Extract zip to a temporary folder
        temp_extract_path = os.path.join(base_path, "temp_extract")
        os.makedirs(temp_extract_path, exist_ok=True)
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_extract_path)
        
        # The first folder inside zip (e.g., afraid/)
        extracted_root = os.path.join(temp_extract_path, class_name)
        
        # Move all images from nested user folders to class folder
        for root, dirs, files in os.walk(extracted_root):
            for file in files:
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    src_file = os.path.join(root, file)
                    shutil.move(src_file, os.path.join(class_folder, file))
        
        # Remove temporary extraction folder
        shutil.rmtree(temp_extract_path)

print("All zip files have been extracted and images organized.")