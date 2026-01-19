@echo off
set PYTHONPATH=%CD%\RT-DETR\rtdetr_pytorch
python RT-DETR/rtdetr_pytorch/tools/train.py -c rtdetr_config/rtdetr_r18_license_plate.yml -t rtdetr_r18vd_coco.pth
pause
