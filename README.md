# DQN Agent for Knister

This project implements a Deep Q-Network (DQN) agent for the dice game [Knister](https://de.wikipedia.org/wiki/W%C3%BCrfel-Bingo).
The goal is to learn a policy that maximizes the final score by choosing where to place the current dice sum (2-12) in a 5x5 grid.

## Project Structure

- `api.py`: game logic (`KnisterGame`, scoring, rules, exceptions).
- `knister_dqn/env.py`: RL environment wrapper (`KnisterEnv`).
- `knister_dqn/QNet.py`: feed-forward Q-network (`QNet`).
- `knister_dqn/replay_buffer.py`: experience replay memory (`ReplayBuffer`).
- `knister_dqn/dqn.py`: DQN agent (policy net, target net, epsilon-greedy, learning).
- `knister_dqn/training.py`: training loop with periodic evaluation.
- `knister_dqn/utils.py`: checkpoint utilities, seeding, policy evaluation.
- `train.ipynb`: training notebook.
- `inference.ipynb`: inference/evaluation notebook.
- `assets/training_curve.png`: learning curve image.
- `checkpoints/checkpoint.pth`: model weights only (for inference).
- `checkpoints/checkpoint_state.pth`: full training state (for resume).

## Environment and State Representation

`KnisterEnv` wraps the original game API and exposes the standard RL interface:

- `reset() -> state`
- `step(action) -> next_state, reward, done`
- `get_action_mask() -> valid_actions_mask`

### State Vector (286 features)

The state is one-hot encoded to avoid forcing the network to learn ordinal relations that are not useful for this game formulation.

- Grid encoding: 25 cells x 11 values (2..12) = 275
- Current dice value encoding: 11

Total: 275 + 11 = 286 features.

## DQN Architecture

The model used in `QNet` is a fully connected MLP:

1. Linear(286 -> 256) + ReLU
2. Linear(256 -> 256) + ReLU
3. Linear(256 -> 128) + ReLU
4. Linear(128 -> 25)

## Action Masking

Invalid actions (already occupied cells) are masked both:

- During action selection (`argmax`): invalid Q-values are forced to a very low value (`-1e9`).
- During Bellman target computation on next state: `max_a' Q_target(s', a')` is computed only over valid actions.

This prevents the agent from exploiting impossible actions and stabilizes learning.

## Reward Design

Base reward `R_game` is the game score increment after each move.

To improve long-horizon behavior (especially for scales), the environment adds reward shaping:

`R_total = R_game + R_shaping`

`R_shaping` includes:

1. A small adjacency bonus (`+0.3`) if the placed value is consecutive to at least one orthogonal neighbor.
2. A penalty if the move breaks a potential scale line (row, column, or diagonal), with magnitude increasing with how many cells were already committed in that line.

## Learning Pipeline

The agent follows standard DQN with target network and replay:

1. Store transitions `(s, a, r, s', done, next_mask)` in replay memory.
2. Every `LEARN_STEP`, sample a minibatch (if enough samples are available).
3. Compute targets:
   - `y = r + gamma * max_a' Q_target(s', a') * (1 - done)`
4. Minimize MSE between `Q_eval(s, a)` and `y`.
5. Soft-update target network:
   - `theta_target <- tau * theta_eval + (1 - tau) * theta_target`

## Training Setup Used in This Project

- `BATCH_SIZE = 64`
- `MEMORY_SIZE = 100000`
- `LEARN_STEP = 5`
- `LEARNING_RATE = 1e-4`
- `TAU = 1e-3`
- `GAMMA = 0.99`
- `EPS_START = 1.0`
- `EPS_END = 0.005`
- `EPS_DECAY = 0.999985`
- `MAX_STEPS = 25`
- `TARGET_SCORE = 65`
- `SEED = 42`
- `EVAL_FREQ = 2000`
- `EVAL_EPISODES = 500`

## Checkpoints

Two files are produced when saving:

- Weights file (`.pth`): policy network weights only.
- State file (`_state.pth`): target net, optimizer state, replay buffer, episode stats, epsilon, and RNG states.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train:

- Open `train.ipynb`
- Set hyperparameters in the config cell
- Run all cells

Evaluate/Infer:

- Open `inference.ipynb`
- Set `CHECKPOINT_PATH` (for example `checkpoints/checkpoint.pth`)
- Set `N_EPISODES`
- Run all cells

## Results

Training and evaluation trend is shown in the figure below:

![](assets/training_curve.png)

The agent starts around random-level performance and converges to an average score around 63-65 points in the final training stage.
