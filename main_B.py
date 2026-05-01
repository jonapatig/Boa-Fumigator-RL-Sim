import random

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import torch as th
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env import VecNormalize

# ================
# ================
TRAINING = False
CONTINUE_TRAINING = False
# ================
# ================
checkpoint_path = "./logs/checkpoints_finalfinalfinal_tier1/ppo_fumigator_finalfinalfinal_tier1_19300000_steps" # Best version
vecnormalize_path = "./logs/checkpoints_finalfinalfinal_tier1/ppo_fumigator_finalfinalfinal_tier1_vecnormalize_19300000_steps.pkl" # Best version

# --- Constants ---
WINDOW_WIDTH, WINDOW_HEIGHT = 800, 800
CELL_SIZE = 40
MARGIN = 5
STEP = CELL_SIZE + MARGIN
ROWS = WINDOW_HEIGHT // STEP
COLS = WINDOW_WIDTH // STEP

GRID_H, GRID_W = ROWS, COLS
MAX_STEPS = 500

STUCK_LIMIT = 200

# Rewards
COVERAGE_REWARD = 5.0
EXPLORATION_BONUS = 1.0
WALL_PENALTY = 0.5
STEP_PENALTY = 0.5
ALREADY_FUMIGATED_PENALTY = 0.05
reward = 0

# No-move penalty settings
NO_MOVE_BASE_PENALTY = 0.3
NO_MOVE_PENALTY_GROWTH = 0.1

logdir = "logs"


class Robot:
    DIRECTIONS = ["N", "E", "S", "W"]

    def __init__(self, row, col, direction="N"):
        self.row, self.col, self.direction = row, col, direction

    def reset(self, row, col, direction="N"):
        self.row, self.col, self.direction = row, col, direction

    def step(self, action, rows, cols, floor_matrix):
        new_r, new_c = self.row, self.col

        if action == 1:  # Forward
            if self.direction == "N":
                new_r -= 1
            elif self.direction == "E":
                new_c += 1
            elif self.direction == "S":
                new_r += 1
            elif self.direction == "W":
                new_c -= 1
        elif action == 2:  # Backward
            if self.direction == "N":
                new_r += 1
            elif self.direction == "E":
                new_c -= 1
            elif self.direction == "S":
                new_r -= 1
            elif self.direction == "W":
                new_c += 1
        elif action == 3:  # Left turn
            idx = self.DIRECTIONS.index(self.direction)
            self.direction = self.DIRECTIONS[(idx - 1) % 4]
            return False
        elif action == 4:  # Right turn
            idx = self.DIRECTIONS.index(self.direction)
            self.direction = self.DIRECTIONS[(idx + 1) % 4]
            return False

        hit_wall = True
        if 0 <= new_r < rows and 0 <= new_c < cols:
            if floor_matrix[new_r][new_c] != 2:
                self.row, self.col = new_r, new_c
                hit_wall = False

        return hit_wall

    def fumigate(self, floor_matrix, rows, cols):
        newly, already = 0, 0
        dist, width = 5, 3
        for d in range(1, dist + 1):
            cr, cc = self.row, self.col
            if self.direction == "N":
                cr -= d
            elif self.direction == "E":
                cc += d
            elif self.direction == "S":
                cr += d
            elif self.direction == "W":
                cc -= d
            if not (0 <= cr < rows and 0 <= cc < cols):
                break
            for offset in range(-(width // 2), (width // 2) + 1):
                tr, tc = cr, cc
                if self.direction in ["N", "S"]:
                    tc += offset
                else:
                    tr += offset
                if 0 <= tr < rows and 0 <= tc < cols:
                    if floor_matrix[tr][tc] == 0:
                        newly += 1
                        floor_matrix[tr][tc] = 1
                    elif floor_matrix[tr][tc] == 1:
                        already += 1
                    # obstacles (2) are ignored: they can't be fumigatated
        return newly, already

    def render(self, surface):
        x, y = self.col * STEP, self.row * STEP
        cx, cy = x + CELL_SIZE // 2, y + CELL_SIZE // 2
        if self.direction == "N":
            pts = [(cx, y), (x, y + CELL_SIZE), (x + CELL_SIZE, y + CELL_SIZE)]
        elif self.direction == "S":
            pts = [(cx, y + CELL_SIZE), (x, y), (x + CELL_SIZE, y)]
        elif self.direction == "E":
            pts = [(x + CELL_SIZE, cy), (x, y), (x, y + CELL_SIZE)]
        elif self.direction == "W":
            pts = [(x, cy), (x + CELL_SIZE, y), (x + CELL_SIZE, y + CELL_SIZE)]
        pygame.draw.polygon(surface, (255, 50, 50), pts)


class GridWorld(gym.Env):

    def __init__(self):
        super().__init__()
        self.rows, self.cols = ROWS, COLS
        # 0:Fwd, 1:Back, 2:Left-turn, 3:Right-turn
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Dict({
            "floor_grid": spaces.Box(low=0.0, high=1.0, shape=(self.rows, self.cols), dtype=np.float32),
            "robot_grid": spaces.Box(low=0.0, high=1.0, shape=(self.rows, self.cols), dtype=np.float32),
            "sensors": spaces.Box(low=0.0, high=1.0, shape=(7,), dtype=np.float32),
        })
        self.robot = Robot(ROWS // 2, COLS // 2)
        self.cleanable_tiles = ROWS * COLS
        self.FIRST_QUART_REWARD = 20.0
        self.SECOND_QUART_REWARD = 20.0
        self.THIRD_QUART_REWARD = 20.0
        self.COMPLETE_COVERAGE_REWARD = 100.0

    def get_floor_grid(self):
        # Robot's own position is NOT marked here; instead in robot_grid.
        g = np.zeros((self.rows, self.cols), dtype=np.float32)
        g[self.floor_matrix == 1] = 0.5  # fumigated
        g[self.floor_matrix == 2] = 1.0  # obstacle
        return g

    def get_robot_grid(self):
        # Direction is encoded in the value (0.25-1.0) at robot's tile.
        g = np.zeros((self.rows, self.cols), dtype=np.float32)
        dir_val = {"N": 0.25, "E": 0.5, "S": 0.75, "W": 1.0}[self.robot.direction]
        g[self.robot.row, self.robot.col] = dir_val
        return g

    def get_observation(self):
        norm_col = self.robot.col / (self.cols - 1)
        norm_row = self.robot.row / (self.rows - 1)
        dir_val = self.robot.DIRECTIONS.index(self.robot.direction) / 3.0

        unfum_n, unfum_e, unfum_s, unfum_w = 0, 0, 0, 0
        total_unfum = 0

        for r in range(self.rows):
            for c in range(self.cols):
                if self.floor_matrix[r, c] == 0:
                    total_unfum += 1
                    if r < self.robot.row: unfum_n += 1
                    if r > self.robot.row: unfum_s += 1
                    if c < self.robot.col: unfum_w += 1
                    if c > self.robot.col: unfum_e += 1

        safe_total = max(1, total_unfum)
        radar = [
            unfum_n / safe_total,
            unfum_e / safe_total,
            unfum_s / safe_total,
            unfum_w / safe_total,
        ]

        sensors = np.array([
            norm_col,
            norm_row,
            dir_val,
            radar[0],
            radar[1],
            radar[2],
            radar[3],
        ], dtype=np.float32)

        return {
            "floor_grid": self.get_floor_grid(),
            "robot_grid": self.get_robot_grid(),
            "sensors": sensors,
        }

    def get_dist_to_nearest_unfum(self):
        unfum_coords = np.argwhere(self.floor_matrix == 0)
        if len(unfum_coords) == 0:
            return 0
        dists = np.abs(unfum_coords[:, 0] - self.robot.row) + np.abs(unfum_coords[:, 1] - self.robot.col)
        return np.min(dists)

    def _bfs_open(self, start_r, start_c):
        """Check which tiles visited with flood-fill from spawn through open tiles (not obstacles)."""
        visited = np.zeros((self.rows, self.cols), dtype=bool)
        if self.floor_matrix[start_r, start_c] != 0:
            return visited
        visited[start_r, start_c] = True
        stack = [(start_r, start_c)]
        while stack:
            r, c = stack.pop()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols \
                        and not visited[nr, nc] and self.floor_matrix[nr, nc] == 0:
                    visited[nr, nc] = True
                    stack.append((nr, nc))
        return visited

    def _is_coverable(self, r, c, reachable):
        """
        True if there exists an open, spawn-reachable cell P such that the
        robot's forward 5-deep x 3-wide cone covers tile (r, c) for at least
        one facing direction. Mirrors the geometry in Robot.fumigate.
        """
        for direction in ("N", "S", "E", "W"):
            for d in range(1, 6):
                for offset in (-1, 0, 1):
                    if direction == "N":
                        pr, pc = r + d, c - offset
                    elif direction == "S":
                        pr, pc = r - d, c - offset
                    elif direction == "E":
                        pr, pc = r - offset, c - d
                    else:  # "W"
                        pr, pc = r - offset, c + d
                    if 0 <= pr < self.rows and 0 <= pc < self.cols and reachable[pr, pc]:
                        return True
        return False

    def _is_solvable(self, spawn_r, spawn_c):
        """
        Map is solvable if every open tile is (a) reachable from spawn and
        (b) coverable by the cone from some reachable position.
        """
        reachable = self._bfs_open(spawn_r, spawn_c)
        for r, c in np.argwhere(self.floor_matrix == 0):
            if not reachable[r, c]:
                return False
            if not self._is_coverable(int(r), int(c), reachable):
                return False
        return True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        global reward
        reward = 0

        self.COMPLETE_COVERAGE_REWARD = 100.0

        # Regenerate map until every open tile is reachable from spawn and in some reachable position's cone
        num_obstacles = 5
        spawn_r = spawn_c = 0
        for _ in range(200):
            self.floor_matrix = np.zeros((self.rows, self.cols), dtype=np.int32)
            for _ in range(num_obstacles):
                r = np.random.randint(0, self.rows - 1)
                c = np.random.randint(0, self.cols - 1)
                self.floor_matrix[r:r + 2, c:c + 2] = 2

            open_coords = np.argwhere(self.floor_matrix == 0)
            if len(open_coords) == 0:
                continue
            idx = np.random.randint(len(open_coords))
            spawn_r, spawn_c = int(open_coords[idx, 0]), int(open_coords[idx, 1])

            if self._is_solvable(spawn_r, spawn_c):
                break

        self.cleanable_tiles = np.count_nonzero(self.floor_matrix == 0)
        self.robot.reset(spawn_r, spawn_c, random.choice(["N", "E", "S", "W"]))

        self.steps = 0
        self.stuck_timer = 0
        self.no_move_streak = 0
        self.FIRST_QUART_REWARD = 20.0
        self.SECOND_QUART_REWARD = 20.0
        self.THIRD_QUART_REWARD = 20.0
        return self.get_observation(), {}

    def step(self, action):
        action = int(action)
        self.steps += 1

        global reward
        reward = -STEP_PENALTY

        covered_before = np.count_nonzero(self.floor_matrix == 1)
        dist_before = self.get_dist_to_nearest_unfum()

        # 4 discrete actions: 0=Fwd, 1=Back, 2=Left, 3=Right
        # Robot class expects 1-4.
        hit_wall = self.robot.step(action + 1, self.rows, self.cols, self.floor_matrix)

        if action in [0, 1]:
            if hit_wall:
                reward = -WALL_PENALTY
            else:
                if self.floor_matrix[self.robot.row][self.robot.col] == 0:
                    reward += EXPLORATION_BONUS
                dist_after = self.get_dist_to_nearest_unfum()
                if dist_after < dist_before:
                    reward += 0.5
                elif dist_after > dist_before:
                    reward -= 0.5

        # auto-fumigates every step
        newly, already = self.robot.fumigate(self.floor_matrix, self.rows, self.cols)
        covered_now = np.count_nonzero(self.floor_matrix == 1)
        coverage_pct = covered_now / max(1, self.cleanable_tiles)

        # Reward newly-fumigated tiles; scales up as more of the floor is covered
        reward += newly * COVERAGE_REWARD * (1 + coverage_pct * 3)

        # Penalty for re-fumigating already-clean tiles; suppressed in endgame (>=90% covered)
        if coverage_pct < 0.90:
            if newly == 0 and already > 0:
                reward -= already * 0.1
            else:
                reward -= already * ALREADY_FUMIGATED_PENALTY

        # milestone bonuses
        if coverage_pct >= 1.0 and self.COMPLETE_COVERAGE_REWARD > 0:
            reward += self.COMPLETE_COVERAGE_REWARD
            self.COMPLETE_COVERAGE_REWARD = 0.0
        elif coverage_pct >= 0.75 and self.THIRD_QUART_REWARD > 0:
            reward += self.THIRD_QUART_REWARD
            self.THIRD_QUART_REWARD = 0
        elif coverage_pct >= 0.50 and self.SECOND_QUART_REWARD > 0:
            reward += self.SECOND_QUART_REWARD
            self.SECOND_QUART_REWARD = 0
        elif coverage_pct >= 0.25 and self.FIRST_QUART_REWARD > 0:
            reward += self.FIRST_QUART_REWARD
            self.FIRST_QUART_REWARD = 0

        # "Productive" = fumigated something new, or moved to a new tile
        productive_action = (newly > 0) or (action in [0, 1] and not hit_wall)

        if productive_action:
            self.no_move_streak = 0
        else:
            self.no_move_streak += 1
            no_move_penalty = NO_MOVE_BASE_PENALTY + (self.no_move_streak - 1) * NO_MOVE_PENALTY_GROWTH
            reward -= no_move_penalty
            if self.no_move_streak >= 3:
                reward -= no_move_penalty

        if covered_now > covered_before:
            self.stuck_timer = 0
        else:
            self.stuck_timer += 1

        terminated = covered_now >= int(self.cleanable_tiles)
        truncated = self.steps >= MAX_STEPS or self.stuck_timer >= STUCK_LIMIT

        # Don't punish stuck-truncation in the endgame — the agent might
        # legitimately need many barren steps to navigate to the last tile.
        if self.stuck_timer >= STUCK_LIMIT and coverage_pct < 0.95:
            reward -= 20.0

        return self.get_observation(), reward, terminated, truncated, {}

    def render(self, surf):
        surf.fill((30, 30, 30))
        for r in range(self.rows):
            for c in range(self.cols):
                x, y = c * STEP, r * STEP
                if self.floor_matrix[r, c] == 0:
                    color = (200, 200, 200)
                elif self.floor_matrix[r, c] == 1:
                    color = (160, 90, 220)
                else:
                    color = (80, 80, 80)

                pygame.draw.rect(surf, color, (x, y, CELL_SIZE, CELL_SIZE))
                if self.floor_matrix[r, c] == 1:
                    pygame.draw.circle(surf, (120, 60, 180), (x + 20, y + 20), 12)
        self.robot.render(surf)


class GridCNNExtractor(BaseFeaturesExtractor):
    """
    Stacks floor_grid + robot_grid as a 2-channel image, runs a small CNN
    over it, then concatenates the flat sensor vector. Spatial structure
    is preserved instead of being flattened away by a vanilla MLP.
    """

    def __init__(self, observation_space, features_dim=256):
        super().__init__(observation_space, features_dim)
        n_rows, n_cols = observation_space["floor_grid"].shape

        self.cnn = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Flatten(),
        )

        with th.no_grad():
            dummy = th.zeros(1, 2, n_rows, n_cols)
            cnn_out_dim = self.cnn(dummy).shape[1]

        sensor_dim = observation_space["sensors"].shape[0]

        self.fc = nn.Sequential(
            nn.Linear(cnn_out_dim + sensor_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        floor = observations["floor_grid"].unsqueeze(1)  # (B, 1, H, W)
        robot = observations["robot_grid"].unsqueeze(1)  # (B, 1, H, W)
        grid = th.cat([floor, robot], dim=1)             # (B, 2, H, W)
        cnn_feat = self.cnn(grid)
        return self.fc(th.cat([cnn_feat, observations["sensors"]], dim=1))


def _pick_device():
    # preference order: Apple Metal (MPS), Nvidia CUDA, else CPU.
    if th.cuda.is_available():
        return "cuda"
    if getattr(th.backends, "mps", None) is not None and th.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    print("Initializing Environments...")

    # One subprocess per performance core on M2 Pro.
    num_cpu = 8
    # rollout size (~4096 transitions per PPO update) kept constant.
    optimal_n_steps = 4096 // num_cpu

    policy_kwargs = dict(
        features_extractor_class=GridCNNExtractor,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )

    device = _pick_device()
    print(f"Using device: {device}")

    if TRAINING:
        # SubprocVecEnv uses real OS processes (one per core), bypassing the GIL.
        env = make_vec_env(GridWorld, n_envs=num_cpu, vec_env_cls=SubprocVecEnv)
        # VecNormalize maintains a running std of returns and divides rewards by it.
        env = VecNormalize(
            env,
            norm_obs=False,
            norm_reward=True,
            clip_reward=10.0,
            gamma=0.99,
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=max(100000 // num_cpu, 1),
            save_path='./logs/checkpoints_finalfinalfinal_tier1/',
            name_prefix='ppo_fumigator_finalfinalfinal_tier1',
            save_vecnormalize=True,
        )

        print("Training Model (This will take a while)...")
        model = PPO(
            "MultiInputPolicy", env, verbose=1,
            learning_rate=4e-4, ent_coef=0.01,
            tensorboard_log=logdir,
            gamma=0.99,
            policy_kwargs=policy_kwargs,
            n_steps=optimal_n_steps,
            batch_size=512,
            device=device,
        )

        model.learn(
            total_timesteps=20000000,
            callback=checkpoint_callback,
            tb_log_name="PPO_finalfinalfinal_tier1",
        )

        print("Training Complete! Rendering...")

    else:
        # Rendering/eval path: policy doesn't need reward normalization. Raw single env is enough.
        env = GridWorld()

        print(f"Loading model from {checkpoint_path}...")
        model = PPO.load(
            checkpoint_path,
            env=env,
            custom_objects={"policy_kwargs": policy_kwargs},
            device=device,
        )

    if CONTINUE_TRAINING:
        # Rebuild a normalized vec env for training, loading saved running stats so reward-normalization running average doesn't get reset
        cont_env = make_vec_env(GridWorld, n_envs=num_cpu, vec_env_cls=SubprocVecEnv)
        cont_env = VecNormalize.load(vecnormalize_path, cont_env)
        cont_env.training = True
        cont_env.norm_reward = True
        model.set_env(cont_env)

        checkpoint_callback = CheckpointCallback(
            save_freq=100000,
            save_path='./logs/checkpoints_finalfinalfinal_tier1/',
            name_prefix='ppo_fumigator_finalfinalfinal_tier1',
            save_vecnormalize=True,
        )

        print("Resuming Training...")

        model.learn(
            total_timesteps=10000000,
            callback=checkpoint_callback,
            reset_num_timesteps=False,
            tb_log_name="PPO_finalfinalfinal_tier1",
        )

        print("Training Complete! Rendering...")

    # rendering through fresh single env: the Gym API expects doesn't match what a VecEnv returns.
    render_env = GridWorld()

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    obs, _ = render_env.reset()

    running = True
    while running:

        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = render_env.step(action)

        render_env.render(screen)
        pygame.display.flip()
        clock.tick(15)

        if terminated or truncated:
            obs, _ = render_env.reset()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    obs, _ = render_env.reset()
    pygame.quit()


if __name__ == "__main__":
    main()
