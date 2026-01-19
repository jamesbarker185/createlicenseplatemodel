set PYTHONPATH=%CD%\YOLOX
python YOLOX/tools/train.py -f yolox_config/yolox_nano_license_plate.py -d 1 -b 16 --fp16 -o -c yolox_nano.pth
