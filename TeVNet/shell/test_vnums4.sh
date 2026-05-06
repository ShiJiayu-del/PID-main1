CUDA_VISIBLE_DEVICES=3 \
python test.py \
--weights-file /path/to/checkpoint \
--image-dir /path/to/data \
--smp_model Unet --smp_encoder resnet18 \
--output-dir /path/to/output \
--vnums 4