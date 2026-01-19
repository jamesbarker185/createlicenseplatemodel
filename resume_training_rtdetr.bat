@echo off
set PYTHONPATH=%CD%\RT-DETR\rtdetr_pytorch
python RT-DETR/rtdetr_pytorch/tools/train.py -c rtdetr_config/rtdetr_r18_license_plate.yml -r RTDETR_outputs/rtdetr_r18_license_plate/checkpoint0045.pth
pause
