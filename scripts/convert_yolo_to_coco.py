import os
import json
import cv2
from tqdm import tqdm
import glob

def yolo_to_coco(images_dir, labels_dir, output_file, class_names):
    # Define categories
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(class_names)]
    
    images = []
    annotations = []
    annotation_id = 1
    image_id = 1
    
    # Get all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(images_dir, '**', ext), recursive=True))
        
    print(f"Found {len(image_files)} images in {images_dir}")
    
    for img_path in tqdm(image_files):
        # Read image to get dimensions
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read image {img_path}")
            continue
            
        height, width, _ = img.shape
        file_name = os.path.basename(img_path)
        
        # Add image info
        image_info = {
            "id": image_id,
            "file_name": file_name,
            "height": height,
            "width": width
        }
        images.append(image_info)
        
        # Construct label path
        # image match: video5_0.jpg -> video5_0.txt
        label_filename = os.path.splitext(file_name)[0] + '.txt'
        label_path = os.path.join(labels_dir, label_filename)
        
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    w = float(parts[3])
                    h = float(parts[4])
                    
                    # Convert to COCO format (x_min, y_min, width, height)
                    x_min = (x_center - w / 2) * width
                    y_min = (y_center - h / 2) * height
                    coco_w = w * width
                    coco_h = h * height
                    
                    annotation = {
                        "id": annotation_id,
                        "image_id": image_id,
                        "category_id": class_id + 1, # Use 1-based indexing (0 is background)
                        "bbox": [x_min, y_min, coco_w, coco_h],
                        "area": coco_w * coco_h,
                        "iscrowd": 0,
                        "segmentation": [] 
                    }
                    annotations.append(annotation)
                    annotation_id += 1
        
        image_id += 1
        
    coco_output = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }
    
    # Ensure directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(coco_output, f)
        
    print(f"Created {output_file} with {len(images)} images and {len(annotations)} annotations")

if __name__ == "__main__":
    base_dir = "dataset"
    classes = ["license_plate"]
    
    # Convert Train
    print("Converting Training Set...")
    yolo_to_coco(
        images_dir=os.path.join(base_dir, "images", "train"),
        labels_dir=os.path.join(base_dir, "labels", "train"),
        output_file=os.path.join(base_dir, "annotations", "train.json"),
        class_names=classes
    )
    
    # Convert Val
    print("Converting Validation Set...")
    yolo_to_coco(
        images_dir=os.path.join(base_dir, "images", "val"),
        labels_dir=os.path.join(base_dir, "labels", "val"),
        output_file=os.path.join(base_dir, "annotations", "val.json"),
        class_names=classes
    )
