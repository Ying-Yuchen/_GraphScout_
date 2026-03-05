#!/bin/bash
set -x

TRAIN_FILE=data/biomedical/train_neo4j_clue.jsonl
VAL_FILE=datasets/biomedical/data.json
MODEL_PATH=path/to/your/model


if [ -z "$TRAIN_FILE" ] || [ -z "$MODEL_PATH" ]; then
  echo "Usage: $0 TRAIN_FILE MODEL_PATH"
  exit 1
fi

HDFS_ROOT=${HDFS_ROOT:-$PWD}
DATA_ROOT=${DATA_ROOT:-$PWD}

project_name=graphscout
experiment_name=4b_biomedical
default_local_dir=checkpoints/$experiment_name


tool_config_path=configs/graph_tool_config_biomedical.yaml
tool_class_path=graphscout/solver_tools/graphscout_tool.py
graph_json_path=datasets/biomedical/graph.json

train_files="['$TRAIN_FILE']"
val_files="['$VAL_FILE']"  

# Algorithm (GRPO)
adv_estimator=grpo
use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=True
kl_loss_coef=0.0001

clip_ratio_low=0.2
clip_ratio_high=0.28

max_prompt_length=4096
max_response_length=8192
actor_lr=1e-6

train_batch_size=16
ppo_mini_batch_size=8
n_resp_per_prompt=8
n_resp_per_prompt_val=8

infer_tp=1
train_sp=1
offload=False

neo4j_user=neo4j
neo4j_password=loveandpeace
neo4j_url=bolt://localhost:7687
neo4j_database=neo4j
neo4j_label=biomedical

actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 1 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 4 ))

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=$adv_estimator \
  algorithm.use_kl_in_reward=$use_kl_in_reward \
  algorithm.kl_ctrl.kl_coef=$kl_coef \
  \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.return_raw_chat=True \
  data.train_batch_size=$train_batch_size \
  data.max_prompt_length=$max_prompt_length \
  data.max_response_length=$max_response_length \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  data.custom_cls.path=$tool_class_path \
  data.custom_cls.name=GraphRLHFDataset \
  +data.neo4j_user=$neo4j_user \
  +data.neo4j_password=$neo4j_password \
  +data.neo4j_label=$neo4j_label \
  +data.neo4j_database=$neo4j_database \
  +data.neo4j_url=$neo4j_url \
  \
  custom_reward_function.path=$tool_class_path \
  custom_reward_function.name=compute_graph_score \
  \
  actor_rollout_ref.model.path=$MODEL_PATH \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  \
  actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
  actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
  actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
  actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
  actor_rollout_ref.actor.clip_ratio_c=10.0 \
  actor_rollout_ref.actor.optim.lr=$actor_lr \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=$train_sp \
  actor_rollout_ref.actor.fsdp_config.param_offload=$offload \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=$offload \
  \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_user_turns=20 \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=21 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
  actor_rollout_ref.rollout.multi_turn.format=hermes \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
  actor_rollout_ref.rollout.n=$n_resp_per_prompt \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.6 \
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
  actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
  \
  trainer.logger=['console','swanlab'] \
  trainer.project_name=$project_name \
  trainer.experiment_name=$experiment_name \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.val_before_train=True \
  trainer.log_val_generations=10 \
  trainer.save_freq=50 \
  trainer.default_local_dir=$default_local_dir \
  trainer.test_freq=50 \
  trainer.rollout_data_dir=train_logs/$experiment_name \
  trainer.validation_data_dir=train_logs/$experiment_name/validation \
  trainer.total_epochs=4 "$@"

