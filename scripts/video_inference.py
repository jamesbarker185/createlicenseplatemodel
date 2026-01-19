import argparse
import os
import cv2
import time
import torch
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import postprocess, vis

class VideoInference:
    def __init__(self, exp_file, ckpt, device="gpu"):
        self.device = device
        
        # Load model
        self.exp = get_exp(exp_file, None)
        self.model = self.exp.get_model()
        self.model.eval()
        
        if device == "gpu":
            self.model.cuda()
        
        try:
            ckpt_data = torch.load(ckpt, map_location="cpu", weights_only=False)
        except TypeError:
             # Fallback for older torch versions 
            ckpt_data = torch.load(ckpt, map_location="cpu")
        self.model.load_state_dict(ckpt_data["model"])
        
        self.test_size = self.exp.test_size
        self.img_transform = ValTransform(legacy=False)
        
        # Timing stats
        self.times = {
            'frame_read': [],
            'preprocessing': [],
            'inference': [],
            'postprocess': [],
            'visualization': [],
            'frame_write': []
        }
    
    def predict_frame(self, img):
        """Run prediction on single frame"""
        # Preprocessing
        t_start = time.time()
        img_tensor, _ = self.img_transform(img, None, self.test_size)
        img_tensor = torch.from_numpy(img_tensor).unsqueeze(0).float()
        if self.device == "gpu":
            img_tensor = img_tensor.cuda()
        self.times['preprocessing'].append(time.time() - t_start)
        
        # Inference
        t_start = time.time()
        with torch.no_grad():
            outputs = self.model(img_tensor)
        self.times['inference'].append(time.time() - t_start)
        
        # Postprocess
        t_start = time.time()
        outputs = postprocess(
            outputs, 
            self.exp.num_classes, 
            self.exp.test_conf, 
            self.exp.nmsthre, 
            class_agnostic=True
        )
        self.times['postprocess'].append(time.time() - t_start)
        
        return outputs
    
    def visualize_detections(self, img, outputs, conf_threshold=0.25):
        """Visualize detections on frame"""
        t_start = time.time()
        
        if outputs[0] is not None:
            output = outputs[0].cpu()
            bboxes = output[:, 0:4]
            scores = output[:, 4] * output[:, 5]
            cls_ids = output[:, 6]
            
            # CRITICAL: Scale coordinates from test_size back to original image size
            orig_h, orig_w = img.shape[:2]
            ratio = min(self.test_size[0] / orig_h, self.test_size[1] / orig_w)
            bboxes_scaled = bboxes.numpy() / ratio
            
            result_img = vis(
                img, 
                bboxes_scaled,
                scores.numpy(),
                cls_ids.numpy(),
                conf_threshold, 
                ["license_plate"]
            )
        else:
            result_img = img
        
        self.times['visualization'].append(time.time() - t_start)
        return result_img
    
    def print_timing_stats(self, total_frames, video_duration):
        """Print detailed timing statistics"""
        print("\n" + "="*60)
        print("TIMING ANALYSIS")
        print("="*60)
        
        total_time = 0
        for stage, times_list in self.times.items():
            if times_list:
                avg_time = sum(times_list) / len(times_list) * 1000  # Convert to ms
                total_stage = sum(times_list)
                total_time += total_stage
                print(f"{stage.replace('_', ' ').title():20s}: {avg_time:7.2f}ms avg | {total_stage:7.2f}s total")
        
        print("-"*60)
        print(f"{'Total Processing Time':20s}: {total_time:7.2f}s")
        print(f"{'Video Duration':20s}: {video_duration:7.2f}s")
        print(f"{'FPS (Processing)':20s}: {total_frames/total_time:7.2f}")
        print(f"{'FPS (Video)':20s}: {total_frames/video_duration:7.2f}")
        print(f"{'Real-time Factor':20s}: {video_duration/total_time:7.2f}x")
        print("="*60)
        
        # Per-frame average
        avg_frame_time = (total_time / total_frames) * 1000
        print(f"\nAverage time per frame: {avg_frame_time:.2f}ms")
        print(f"Theoretical max FPS: {1000/avg_frame_time:.2f}")

def main(args):
    print(f"Processing video: {args.video}")
    
    # Initialize model
    print("Loading model...")
    model_start = time.time()
    inferencer = VideoInference(args.exp_file, args.ckpt, args.device)
    print(f"Model loaded in {time.time() - model_start:.2f}s")
    
    # Open video
    print(f"\nOpening video file...")
    cap = cv2.VideoCapture(args.video)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video file {args.video}")
        return
    
    # Video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    print(f"Video properties:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {duration:.2f}s")
    
    # Setup output video
    output_path = args.output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\nProcessing frames...")
    frame_count = 0
    detections_count = 0
    
    overall_start = time.time()
    
    while True:
        # Read frame
        t_start = time.time()
        ret, frame = cap.read()
        inferencer.times['frame_read'].append(time.time() - t_start)
        
        if not ret:
            break
        
        frame_count += 1
        
        # Run detection
        outputs = inferencer.predict_frame(frame)
        
        # Visualize
        result_frame = inferencer.visualize_detections(frame, outputs, args.conf)
        
        # Count detections
        if outputs[0] is not None:
            detections_count += len(outputs[0])
        
        # Write frame
        t_start = time.time()
        out.write(result_frame)
        inferencer.times['frame_write'].append(time.time() - t_start)
        
        # Progress
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            elapsed = time.time() - overall_start
            eta = (elapsed / frame_count) * (total_frames - frame_count)
            print(f"  Progress: {frame_count}/{total_frames} ({progress:.1f}%) | "
                  f"Elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s")
    
    overall_time = time.time() - overall_start
    
    # Cleanup
    cap.release()
    out.release()
    
    # Print results
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Output saved to: {output_path}")
    print(f"Frames processed: {frame_count}")
    print(f"Total detections: {detections_count}")
    print(f"Average detections per frame: {detections_count/frame_count:.2f}")
    print(f"Overall processing time: {overall_time:.2f}s")
    
    # Detailed timing stats
    inferencer.print_timing_stats(frame_count, duration)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--exp_file", type=str, required=True, help="Experiment config file")
    parser.add_argument("-c", "--ckpt", type=str, required=True, help="Checkpoint file")
    parser.add_argument("-v", "--video", type=str, required=True, help="Path to video file")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--device", type=str, default="gpu", help="Device: gpu or cpu")
    parser.add_argument("-o", "--output", type=str, default="output_video.mp4", help="Output video path")
    
    args = parser.parse_args()
    main(args)
