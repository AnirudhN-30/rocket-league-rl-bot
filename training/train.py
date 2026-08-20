import argparse
from pathlib import Path

from environment import build_env


def main():
    parser = argparse.ArgumentParser(description="Train the 9-action ball follower with PPO.")
    parser.add_argument("--timesteps", type=int, default=5_000_000)
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=50_000)
    args = parser.parse_args()

    from rlgym_ppo import Learner
    checkpoint_dir = Path("training/checkpoints/ball-follower-v2-ppo")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    learner = Learner(
        build_env,
        n_proc=args.processes,
        min_inference_size=max(1, args.processes // 2),
        checkpoints_save_folder=str(checkpoint_dir),
        add_unix_timestamp=False,
        checkpoint_load_folder=None if args.no_resume else "latest",
        n_checkpoints_to_keep=5,
        timestep_limit=args.timesteps,
        save_every_ts=max(100_000, args.batch_size),
        ts_per_iteration=args.batch_size,
        exp_buffer_size=args.batch_size * 3,
        ppo_batch_size=args.batch_size,
        ppo_minibatch_size=min(10_000, args.batch_size),
        ppo_epochs=3,
        policy_lr=args.learning_rate,
        critic_lr=args.learning_rate,
        ppo_ent_coef=args.entropy,
        policy_layer_sizes=(256, 256),
        critic_layer_sizes=(256, 256),
        standardize_returns=True,
        standardize_obs=False,
        log_to_wandb=False,
    )
    learner.learn()


if __name__ == "__main__":
    main()
