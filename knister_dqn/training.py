from __future__ import annotations
import itertools
import os
import random
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm
from .utils import evaluate_policy, save_checkpoint


def train(
    env,
    agent,
    n_episodes: int | None,
    max_steps: int,
    eps_start: float,
    eps_end: float,
    eps_decay: float,
    target_score,
    recent_episodes: int,
    save_path: str,
    eval_freq: int,
    eval_episodes: int,
    checkpoint_path: str | None = None,
):
    """
    Executes the reinforcement learning training loop for the DQN agent.

    Args:
        env: The environment.
        agent: The DQN agent to train.
        n_episodes: Number of episodes to train for (None for infinite training).
        max_steps: Maximum number of steps per episode.
        eps_start: Initial exploration rate.
        eps_end: Final exploration rate.
        eps_decay: Rate of decay for exploration rate.
        target_score: Target score to reach for early stopping.
        recent_episodes: Number of episodes to consider for rolling average.
        save_path: Path to save the best model.
        eval_freq: Frequency of evaluation episodes.
        eval_episodes: Number of episodes to evaluate.
        checkpoint_path: Path to a checkpoint to resume training from (the state path is the checkpoint_path_name + '_state.pth').
    """

    print("Starting training (Press CTRL+C to stop and save)")

    scores: list[float] = []
    eval_scores: list[float] = []
    epsilon = eps_start
    best_eval_score = -float("inf")
    best_model_path = None
    last_eval_score = 0.0
    start_episode = 0

    if checkpoint_path:
        print(f"Attempting to resume from {checkpoint_path}...")

        state_path = checkpoint_path.replace(".pth", "_state.pth")
        checkpoint_data = agent.load(checkpoint_path, training_state_path=state_path)

        if checkpoint_data:
            # Restore training variables
            epsilon = checkpoint_data.get("epsilon", eps_start)
            scores = checkpoint_data.get("scores", [])
            eval_scores = checkpoint_data.get("eval_scores", [])
            best_eval_score = checkpoint_data.get("best_eval_score", -float("inf"))
            start_episode = checkpoint_data.get("episode", 0) + 1

            # Restore Random Seeds for reproducibility
            if "rng_state" in checkpoint_data:
                random.setstate(checkpoint_data["rng_state"])
            if "np_rng_state" in checkpoint_data:
                np.random.set_state(checkpoint_data["np_rng_state"])
            if "torch_rng_state" in checkpoint_data:
                torch.set_rng_state(checkpoint_data["torch_rng_state"])

            print(f"Resumed successfully at Episode {start_episode}")
            print(f"Current Epsilon: {epsilon:.4f}, Best Eval Score: {best_eval_score:.2f}")
        else:
            print("Checkpoint not found or failed to load. Starting fresh.")

    # Define Iterator
    if n_episodes is not None:
        iterator = range(start_episode, n_episodes)
        total_steps = n_episodes
    else:
        iterator = itertools.count(start=start_episode)
        total_steps = None

    pbar = tqdm(iterator, total=total_steps, initial=start_episode, ascii=True)

    try:
        for e in pbar:
            state = env.reset()
            done = False
            mask = env.get_action_mask()
            step_count = 0

            while not done and step_count < max_steps:
                # Select and perform action
                action = agent.getAction(state, mask, epsilon)
                next_state, reward, done = env.step(action)
                next_mask = env.get_action_mask()

                # Store transition in replay memory and trigger learning
                agent.save2Memory(state, action, reward, next_state, done, next_mask)

                state = next_state
                mask = next_mask
                step_count += 1

            # Record final game score and decay exploration rate
            final_score = env.get_score()
            scores.append(final_score)
            epsilon = max(eps_end, epsilon * eps_decay)

            # Evaluation
            if e > 0 and e % eval_freq == 0:
                # Test current policy without exploration (epsilon=0)
                last_eval_score = evaluate_policy(agent, env, n_episodes=eval_episodes)
                eval_scores.append(last_eval_score)

                if last_eval_score > best_eval_score:
                    if best_model_path is not None and os.path.exists(best_model_path):
                        try:
                            os.remove(best_model_path)
                            os.remove(best_model_path.replace(".pth", "_state.pth"))
                        except OSError:
                            pass

                    # Clean up old best model and save new best model
                    best_eval_score = last_eval_score
                    best_model_path = f"best_model_{best_eval_score:.2f}.pth"
                    save_checkpoint(agent, best_model_path, e, epsilon, best_eval_score, scores, eval_scores)

                # Early stopping
                if target_score is not None and last_eval_score >= target_score:
                    pbar.close()
                    print(f"\nTarget score {target_score} reached! Eval Score: {last_eval_score:.2f}")
                    break

            # Calculate rolling average
            train_avg = float(np.mean(scores[-recent_episodes:])) if len(scores) >= recent_episodes else float(np.mean(scores))

            pbar.set_postfix({
                "Eps": f"{epsilon:.4f}",
                "Train": f"{train_avg:.1f}",
                "Eval": f"{last_eval_score:.1f}",
                "Best": f"{best_eval_score:.1f}",
            })

    except KeyboardInterrupt:
        pbar.close()
        print("\n\nTraining INTERRUPTED (CTRL+C)!")

    # Save Final Checkpoint
    save_checkpoint(agent, save_path, (n_episodes if n_episodes else e), epsilon, best_eval_score, scores, eval_scores)
    print(f"Final Checkpoint saved at: {save_path} (and {save_path.replace('.pth', '_state.pth')})")

    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(scores, alpha=0.3, label="Training (Noisy)")
    if eval_scores:
        eval_x = [i * eval_freq for i in range(1, len(eval_scores) + 1)]
        plt.plot(eval_x, eval_scores, color="red", linewidth=2, label="Evaluation (Clean)")
    plt.legend()
    plt.title("Training vs Evaluation Performance")
    plt.savefig("training_curve.png")
    print("Training curve plot saved to disk.")

    if str(getattr(agent, "device", "cpu")) == "cuda":
        torch.cuda.empty_cache()