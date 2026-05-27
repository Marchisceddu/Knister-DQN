from __future__ import annotations
import numpy as np
from api import KnisterGame, InvalidAction


class KnisterEnv:
    """   
    Environment for the Knister game.

    Methods:
        - reset(): Resets the game and returns the initial state.
        - step(action): Executes the given action and returns (next_state, reward, done).
        - get_state(): Returns the current state as a one-hot encoded vector.
        - get_action_mask(): Returns a boolean mask of valid actions.
        - get_score(): Returns the current score of the game.
    """

    def __init__(self):
        self.game = KnisterGame()
        self.size = self.game.SIZE
        self.n_actions = self.size * self.size
        self.n_dice_values = 11  # 2-12
        self.n_states = self.n_actions * self.n_dice_values + self.n_dice_values # 25 cells * 11 one-hot values + 11 for current die

    def reset(self) -> np.ndarray:
        """Resets the game to the initial state."""
        self.game.new_game()
        return self.get_state()

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        """
        Executes the given action in the environment.

        Args:
            action (int): The action to execute (0-24).
        Returns:
            next_state (np.ndarray): The next state after the action.
            reward (float): The reward received after executing the action.
            done (bool): Whether the game has finished.
        """
        grid_before = self.game.get_grid().copy()
        current_roll = self.game.get_current_roll()

        try:
            self.game.choose_action(action)

            reward = self.game.get_last_reward()
            shaping_correction = self._calculate_shaping(grid_before, action, current_roll)
            total_reward = reward + shaping_correction

            done = self.game.has_finished()
            next_state = self.get_state()
            return next_state, float(total_reward), done

        except InvalidAction:
            return self.get_state(), -5.0, self.game.has_finished()

    def _calculate_shaping(self, grid: np.ndarray, action: int, value: int) -> float:
        """
        Calculates the reward shaping based on the current grid, action, and value.

        - penalizes if a move "breaks" a potential scale (unique and compact values) in
          one of the involved lines (row/column/diagonals)
        - gives a small bonus if the value is adjacent (in the grid) to a value differing by 1

        Args:
            grid (np.ndarray): The grid before the action.
            action (int): The action taken.
            value (int): The value placed in the grid.
        Returns:
            float: The shaping reward/penalty.
        """

        def is_potential_scale(vals: np.ndarray) -> bool:
            """
            Checks if the given values can form a scale (unique and compact).

            Args:
                vals (np.ndarray): Array of integer values.
            Returns:
                bool: True if values can form a scale, False otherwise.
            """
            return (len(set(vals)) == len(vals)) and (np.max(vals) - np.min(vals) < 5)

        row, col = divmod(action, self.size)
        total_shaping = 0.0

        lines_to_check = [grid[row, :], grid[:, col]] # row and column
        if row == col:
            lines_to_check.append(np.diag(grid)) # main diagonal
        if row + col == self.size - 1:
            lines_to_check.append(np.diag(np.fliplr(grid))) # anti diagonal

        # Get neighbors of the cell
        neighbors: list[float] = []
        if row > 0: neighbors.append(grid[row - 1, col])
        if row < self.size - 1: neighbors.append(grid[row + 1, col])
        if col > 0: neighbors.append(grid[row, col - 1])
        if col < self.size - 1: neighbors.append(grid[row, col + 1])

        for line in lines_to_check:
            existing = line[line > 0]

            # Skip if no existing values in the line
            if len(existing) < 1:
                continue

            # Penality for breaking a potential scale
            if is_potential_scale(existing) and not is_potential_scale(np.append(existing, value)):
                # The penalty increases with the number of existing values
                total_shaping -= float(len(existing))

            # Small incentive: having a neighbor with a difference of 1 helps create sequences.
            for n in neighbors:
                if n > 0 and abs(n - value) == 1:
                    total_shaping += 0.3
                    break

        return float(total_shaping)

    def get_state(self) -> np.ndarray:
        """
        Returns the current state as a one-hot encoded vector.
        The state is a one-hot encoding of the grid and the current roll.

        Returns:
            np.ndarray: The one-hot encoded state vector.
        """
        grid = self.game.get_grid().flatten()
        roll = self.game.get_current_roll()

        # One-hot encoding of the grid
        oh_grid = np.zeros((25, 11), dtype=np.float32)
        mask = grid > 0
        if np.any(mask):
            vals = grid[mask] - 2  # 2-12 -> 0-10
            oh_grid[mask, vals] = 1.0

        # One-hot encoding of the current dice roll
        oh_dice = np.zeros(11, dtype=np.float32)
        if roll is not None:
            oh_dice[roll - 2] = 1.0

        return np.concatenate([oh_grid.flatten(), oh_dice])

    def get_action_mask(self) -> np.ndarray:
        """
        Returns a boolean mask where True indicates a valid action (empty cell).

        Returns:
            np.ndarray: Boolean mask of valid actions.
        """
        mask = np.zeros(self.n_actions, dtype=bool)
        available = self.game.get_available_actions()
        mask[available] = True
        return mask

    def get_score(self) -> int:
        """Returns the current score of the game."""
        return int(self.game.get_total_reward())