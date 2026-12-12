from ultralytics import YOLO
import os
0
# Load the model
print("Loading YOLO model...")
model = YOLO("yolo11n.pt")
# Get images from folder
image_folder = "kaggle_dataset/market-1501/Market-1501-v15.09.15/bounding_box_test"
all_images = os.listdir(image_folder)

# Filter only jpg files
jpg_images = []
for img in all_images:
    if img.endswith(".jpg"):
        jpg_images.append(img)

# Take only 15 images
images_to_process = jpg_images[:15]

total_images = len(images_to_process)
print(f"Total images to process: {total_images}")
print("Starting detection...\n")

# Process each image
count = 0
for image_name in images_to_process:
    count = count + 1
    remaining = total_images - count
    
    image_path = image_folder + "/" + image_name
    print(f"Image {count}/{total_images} | Remaining: {remaining} | File: {image_name}")
    
    # Detect objects
    result = model(image_path)
    
    # Show how many objects found
    boxes = result[0].boxes
    print(f"  -> Found {len(boxes)} objects")
    print()

print("Detection completed!")
print("Check the 'runs' folder to see results")
