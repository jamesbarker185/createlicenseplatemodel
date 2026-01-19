
import torch
import os
import sys

# Add project root to path so we can ensure yolox imports work if needed, though we might just inspect the dict
sys.path.append(os.getcwd())

def inspect_checkpoint(ckpt_path):
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        return

    with open("inspection_result.txt", "w", encoding="utf-8") as f:
        f.write(f"Loading checkpoint: {ckpt_path}\n")
        
        # Set weights_only=False to handle numpy 2.x globals if needed
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        
        if "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
            
        f.write(f"Checkpoint Header Keys: {list(ckpt.keys()) if isinstance(ckpt, dict) else 'Not a dict'}\n")
        
        f.write("\n--- Layer Shapes ---\n")
        count = 0
        for k, v in state_dict.items():
            if "num_batches_tracked" in k:
                continue
            f.write(f"{k}: {v.shape}\n")
            count += 1
            if count > 50: 
                break
                
        f.write("\n--- Specific Layer Check ---\n")
        keys_to_check = [
            "backbone.backbone.stem.conv.weight",
            "backbone.backbone.dark2.0.conv.weight",
            "backbone.backbone.dark3.0.conv.weight",
            "backbone.backbone.dark4.0.conv.weight",
        ]
        
        for k in keys_to_check:
            if k in state_dict:
                w = state_dict[k]
                f.write(f"{k}: shape={w.shape}\n")


if __name__ == "__main__":
    ckpt_path = r"YOLOX_outputs\yolox_nano_license_plate\best_ckpt.pth"
    inspect_checkpoint(ckpt_path)
