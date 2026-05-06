CUDA_VISIBLE_DEVICES=3 \
python train.py \
--smp_model Unet --smp_encoder resnet18 --smp_encoder_weights imagenet \
--num-epochs 1000 \
--num-epochs-save 50 \
--num-epochs-val 10 \
--outputs-dir /home/user/4T_Storage/SJY/Infrared/PID-main/TeVNet/outputs \
--batch-size 32 \
--lr 0.001 \
--train-dir /home/user/4T_Storage/SJY/Infrared/datasets/kaist/visible/train \
--eval-dir /home/user/4T_Storage/SJY/Infrared/datasets/kaist/visible/test \
--vnums 4 \
--use-swanlab \
--resume /home/user/4T_Storage/SJY/Infrared/PID-main/TeVNet/outputs/last.pth \
--start_epoch 509 \
--swanlab-run-id rpxim3bs6wrpxepsaxaw8