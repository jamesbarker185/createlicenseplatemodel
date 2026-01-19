
import torch
from torch.utils.data.sampler import BatchSampler, SequentialSampler
from yolox.data.samplers import YoloBatchSampler

def test():
    data_source = [1, 2, 3, 4]
    sampler = SequentialSampler(data_source)
    batch_size = 2
    
    print("Testing YoloBatchSampler init...")
    try:
        bs = YoloBatchSampler(
            sampler,
            batch_size,
            False,
            mosaic=True
        )
        print("Success!")
    except Exception as e:
        print(f"Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test()
