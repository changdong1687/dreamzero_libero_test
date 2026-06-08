# train
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
NUM_GPUS=2 \
  PER_DEVICE_BATCH_SIZE=8 \
  GRADIENT_ACCUMULATION_STEPS=1 \
  LIBERO_DATA_ROOT=./data/libero_spatial_lerobot_chunked_ee/ \
  WAN_CKPT_DIR=./checkpoints/Wan2.2-TI2V-5B \
  IMAGE_ENCODER_PATH=./checkpoints/Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
  OUTPUT_DIR=./checkpoints/dreamzero_libero_wan22_2gpu_gbs16 \
  bash scripts/train/libero_training_wan22.sh

NUM_GPUS=2 \
  PER_DEVICE_BATCH_SIZE=8 \
  GRADIENT_ACCUMULATION_STEPS=1 \
  LIBERO_DATA_ROOT=./data/libero_spatial_lerobot_chunked_ee/ \
  WAN_CKPT_DIR=./checkpoints/Wan2.2-TI2V-5B \
  IMAGE_ENCODER_PATH=./checkpoints/Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
  OUTPUT_DIR=./checkpoints/dreamzero_libero_wan22_2gpu_gbs16 \
  RESUME_FROM_CHECKPOINT=./checkpoints/dreamzero_libero_wan22_2gpu_gbs16/checkpoint-5500 \
  SAVE_STEPS=2000 \
  bash scripts/train/libero_training_wan22.sh

# eval using our model
# server
MODEL_PATH=./checkpoints/dreamzero_libero_wan22_2gpu_gbs16/checkpoint-9500 \
  METADATA_DATASET_PATH=./data/libero_spatial_lerobot_chunked_ee \
  DEVICE=cuda:0 \
  NUM_GPUS=1 \
  MAX_CHUNK_SIZE=4 \
  NUM_FRAME_PER_BLOCK=2 \
  bash scripts/eval/libero_single_task_server.sh

# client
CHECKPOINT_PATH=./checkpoints/dreamzero_libero_wan22_2gpu_gbs16/checkpoint-9500 \
  LIBERO_ROOT=/inspire/hdd/project/realtimedecisionmaking/chentao-25011/surd/codes/LIBERO \
  SERVER_HOST=127.0.0.1 \
  SERVER_PORT=8000 \
  BENCHMARK_NAME=libero_spatial \
  TASK_IDS="2" \
  N_EVAL=1 \
  OPEN_LOOP_HORIZON=4 \
  CAMERA_HEIGHT=128 \
  CAMERA_WIDTH=128 \
  OUTPUT_DIR=./runs/libero_spatial_wan22_ckpt9500_eval \
  SAVE_VIDEO=true \
  SAVE_VIDEO_PRED=false \
  bash scripts/eval/libero_single_task_client.sh


# eval using the pretrained model
# server part
MODEL_PATH=/inspire/hdd/project/realtimedecisionmaking/chentao-25011/surd/codes/RLinf/dreamzero/ckpts/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Step18000 \
  METADATA_DATASET_PATH=./data/libero_spatial_lerobot_chunked_ee \
  DEVICE=cuda:0 \
  NUM_GPUS=1 \
  bash scripts/eval/libero_single_task_server.sh

# client part
CHECKPOINT_PATH=/inspire/hdd/project/realtimedecisionmaking/chentao-25011/surd/codes/RLinf/dreamzero/ckpts/RLinf-DreamZero-WAN2.2-5B-LIBERO-SFT-Step18000 \
  LIBERO_ROOT=/inspire/hdd/project/realtimedecisionmaking/chentao-25011/surd/codes/LIBERO \
  SERVER_HOST=127.0.0.1 \
  SERVER_PORT=8000 \
  BENCHMARK_NAME=libero_spatial \
  TASK_IDS="2" \
  N_EVAL=1 \
  OPEN_LOOP_HORIZON=4 \
  OUTPUT_DIR=./runs/rli_nf_ckpt_test1 \
  SAVE_VIDEO=true \
  SAVE_VIDEO_PRED=true \
  bash scripts/eval/libero_single_task_client.sh

## diagnose
  python eval_utils/diagnose_libero_fit.py \
    --model-path ./checkpoints/dreamzero_libero_wan22_2gpu_gbs16/checkpoint-9500 \
    --metadata-dataset-path ./data/libero_spatial_lerobot_chunked_ee \
    --demo-file /inspire/hdd/project/realtimedecisionmaking/chentao-25011/surd/codes/datasets/libero_spatial/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate_demo.hdf5 \
    --libero-root /inspire/hdd/project/realtimedecisionmaking/chentao-25011/surd/codes/LIBERO \
    --benchmark-name libero_spatial \
    --task-id 2 \
    --offline-only \
    --alignment teacher_forced_open_loop \
    --open-loop-horizon 4 \
    --demo-ids 0 \
    --max-offline-steps 20 \
    --device cuda:0 \
    --output-dir ./runs/diag_wan22_ckpt9500_task2