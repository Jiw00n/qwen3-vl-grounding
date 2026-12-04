#!/bin/bash

set -e
set -x

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
EASYR1=${ROOT}/easyr1

MODEL_PATH=${ROOT}/Qwen3-VL-4B-Instruct
TRAIN_FILE=${ROOT}/datasets/screenspot-v2/easyr1/train.parquet
VAL_FILE=${ROOT}/datasets/screenspot-v2/easyr1/validation.parquet

# GPUS: comma-separated GPU ids to use; n_gpus_per_node follows that count.
GPUS="${GPUS:-0,1,2,3}"
N_GPUS=$(awk -F, '{print NF}' <<< "${GPUS}")

# Memory knobs for runs with few GPUs. Defaults match the 8B experiment; they
# trade speed for GPU memory and do not change batch sizes or the optimization.
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.50}"
FSDP_CPU_OFFLOAD="${FSDP_CPU_OFFLOAD:-false}"

cd ${EASYR1}

source .venv-easyr1/bin/activate

export CUDA_VISIBLE_DEVICES=${GPUS}
export TOKENIZERS_PARALLELISM=false

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=${TRAIN_FILE} \
    data.val_files=${VAL_FILE} \
    data.prompt_key=problem \
    data.answer_key=answer \
    data.image_key=images \
    data.max_prompt_length=8192 \
    data.max_response_length=128 \
    data.rollout_batch_size=16 \
    data.val_batch_size=64 \
    data.format_prompt=examples/format_prompt/screenspot_v2.jinja \
    data.shuffle=true \
    data.seed=42 \
    data.min_pixels=262144 \
    data.max_pixels=2359296 \
    data.filter_overlong_prompts=false \
    algorithm.adv_estimator=grpo \
    algorithm.disable_kl=false \
    algorithm.use_kl_loss=true \
    algorithm.kl_penalty=low_var_kl \
    algorithm.kl_coef=1.0e-2 \
    worker.actor.global_batch_size=16 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.max_grad_norm=1.0 \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.enable_gradient_checkpointing=true \
    worker.actor.model.freeze_vision_tower=false \
    worker.actor.model.lora.rank=0 \
    worker.actor.optim.lr=1.0e-6 \
    worker.actor.optim.weight_decay=1.0e-2 \
    worker.actor.optim.lr_warmup_ratio=0.05 \
    worker.actor.optim.lr_scheduler_type=constant \
    worker.actor.fsdp.enable_full_shard=true \
    worker.actor.fsdp.enable_cpu_offload=${FSDP_CPU_OFFLOAD} \
    worker.actor.offload.offload_params=true \
    worker.actor.offload.offload_optimizer=true \
    worker.rollout.n=8 \
    worker.rollout.temperature=1.0 \
    worker.rollout.top_p=1.0 \
    worker.rollout.val_override_config.temperature=0.0 \
    worker.rollout.val_override_config.top_p=1.0 \
    worker.rollout.val_override_config.n=1 \
    worker.rollout.limit_images=1 \
    worker.rollout.gpu_memory_utilization=${ROLLOUT_GPU_UTIL} \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.max_num_batched_tokens=16384 \
    worker.reward.reward_function=examples/reward_function/screenspot_v2.py:compute_score \
    trainer.total_epochs=3 \
    trainer.project_name=qwen3_vl_gui_specialization \
    trainer.experiment_name=qwen3_vl_4b_screenspot_v2_grpo \
    trainer.logger='["file"]' \
    trainer.n_gpus_per_node=${N_GPUS} \
    trainer.nnodes=1 \
    trainer.val_before_train=true \
    trainer.val_freq=10 \
    trainer.val_generations_to_log=10 \
    trainer.save_freq=20 \
    trainer.save_limit=10
