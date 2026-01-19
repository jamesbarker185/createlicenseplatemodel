import sys
import os

# Add the YOLOX subfolder to the python path if it exists
project_root = os.getcwd()
yolox_path = os.path.join(project_root, "YOLOX")
if os.path.exists(yolox_path):
    sys.path.append(yolox_path)

import argparse
import cv2
import torch
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess, vis

def predictor(img, model, exp, cls_names, device):
    test_size = exp.test_size
    img_transform = ValTransform(legacy=False)
    
    img, _ = img_transform(img, None, test_size)
    img = torch.from_numpy(img).unsqueeze(0)
    img = img.float()
    
    if device == "gpu":
        img = img.cuda()
    
    with torch.no_grad():
        outputs = model(img)
        outputs = postprocess(
            outputs, 
            exp.num_classes, 
            exp.test_conf, 
            exp.nmsthre, 
            class_agnostic=True
        )
    return outputs

def main(args):
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    model = exp.get_model()
    model.eval()
    
    if args.device == "gpu":
        model.cuda()
    
    try:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    
    # Process images
    image_files = [f for f in os.listdir(args.path) if f.endswith(('.jpg', '.png'))]
    
    for img_name in image_files:
        img_path = os.path.join(args.path, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
        
        # Store original dimensions for coordinate scaling
        orig_h, orig_w = img.shape[:2]
        
        outputs = predictor(img, model, exp, ["license_plate"], args.device)
        
        if outputs[0] is not None:
            output = outputs[0].cpu()
            bboxes = output[:, 0:4]
            scores = output[:, 4] * output[:, 5]
            cls_ids = output[:, 6]
            
            # CRITICAL: Scale coordinates from test_size back to original image size
            # Model outputs are in test_size (416x416) space
            test_size = exp.test_size
            ratio = min(test_size[0] / orig_h, test_size[1] / orig_w)
            
            # Scale bounding boxes back to original image dimensions
            bboxes_scaled = bboxes.numpy() / ratio
            
            result_img = vis(
                img, 
                bboxes_scaled,
                scores.numpy(),
                cls_ids.numpy(),
                args.conf, 
                ["license_plate"]
            )
            cv2.imwrite(os.path.join(output_dir, img_name), result_img)
            print(f"Processed {img_name} - Detected objects")
        else:
            print(f"Processed {img_name} - No detections")
            cv2.imwrite(os.path.join(output_dir, img_name), img)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--exp_file", type=str, required=True, help="Experiment config file")
    parser.add_argument("-c", "--ckpt", type=str, required=True, help="Checkpoint file")
    parser.add_argument("-p", "--path", type=str, default="dataset/images/val", help="Path to images")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--nms", type=float, default=0.45, help="NMS threshold")
    parser.add_argument("--device", type=str, default="gpu", help="dervice: gpu or cpu")
    parser.add_argument("--output_dir", type=str, default="inference_results", help="Output directory")
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    
    args = parser.parse_args()
    main(args)
