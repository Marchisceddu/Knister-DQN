from __future__ import annotations
import random
import numpy as np
import torch


def save_checkpoint(
    agent,
    filename: str,
    current_episode: int,
    current_eps: float,
    current_best: float,
    scores,
    eval_scores,
) -> str:
    """
    Save the agent's model and training state as a checkpoint.

    Args:
        agent: The DQN agent to save.
        filename (str): The filename to save the model weights.
        current_episode (int): The current episode number.
        current_eps (float): The current epsilon value.
        current_best (float): The best evaluation score so far.
        scores (list): List of training scores.
        eval_scores (list): List of evaluation scores.

    Returns:
        str: The filename where the training state is saved.
    """
    state_filename = filename.replace(".pth", "_state.pth")
    agent.save(
        model_path=filename,
        training_state_path=state_filename,
        episode=current_episode,
        epsilon=current_eps,
        scores=scores,
        eval_scores=eval_scores,
        best_eval_score=current_best,
        rng_state=random.getstate(),
        np_rng_state=np.random.get_state(),
        torch_rng_state=torch.get_rng_state(),
    )
    return state_filename


def set_seed(seed: int):
    """
    Set the random seed for reproducibility.

    Args:
        seed (int): The seed value to set.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Seed globale impostato a: {seed}")


def evaluate_policy(agent, env, n_episodes: int = 500) -> float:
    """
    Evaluate the policy of the agent on a given environment for a number of episodes.
    Use epsilon=0.0 to ensure deterministic actions.

    Args:
        agent (Agent): The agent to evaluate.
        env (Environment): The environment to evaluate the agent on.
        n_episodes (int): The number of episodes to evaluate the agent on.

    Returns:
        float: The average score of the agent over the given number of episodes.
    """
    agent.net_eval.eval()
    scores = []

    for _ in range(n_episodes):
        state = env.reset()
        done = False
        mask = env.get_action_mask()

        while not done:
            action = agent.getAction(state, mask, epsilon=0.0)
            state, _, done = env.step(action)
            mask = env.get_action_mask()

        scores.append(env.get_score())

    return float(np.mean(scores))