"""
Visualize the trained v5 fumigator agent's spatial inputs and CNN feature maps.

Loads `ppo_fumigator_finalfinalfinal_tier1_19400000_steps`, runs one episode,
and saves PNGs for sampled timesteps showing:
  - floor_grid + robot_grid (the model's two spatial inputs)
  - the 32 feature maps from each of the 3 conv layers (post-ReLU)

Output goes to ./viz/.
"""
import os
import importlib.util
from pathlib import Path

import numpy as np
import torch as th
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# ---- Config ----
V5_FILE = "main_obstacles5(finalfinalfinal).py"
CHECKPOINT = "./logs/checkpoints_finalfinalfinal_tier1/ppo_fumigator_finalfinalfinal_tier1_19400000_steps"
OUT_DIR = Path("./viz")
SAMPLE_FRACTIONS = [0.0, 0.25, 0.5, 0.75, 1.0]   # which timesteps to snapshot
MAX_EPISODE_STEPS = 250                            # cap so things stay fast


def import_v5():
    """Import the v5 module despite its parens-in-filename."""
    spec = importlib.util.spec_from_file_location("v5", V5_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_episode(env, model, max_steps):
    """
    Step through one episode. Returns:
      obs_history:  list of (floor_grid, robot_grid) tuples
      feat_history: list of dicts {layer_name: tensor(32, H, W)}
    """
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    obs_history = []
    feat_history = []

    # Hooks capture the post-ReLU activations of each conv block.
    # CNN layout (from v5): Conv2d, ReLU, Conv2d, ReLU, Conv2d, ReLU, Flatten
    cnn = model.policy.features_extractor.cnn
    captured = {}

    def make_hook(name):
        def hook(_module, _input, output):
            captured[name] = output.detach().cpu().numpy()[0]  # batch=1
        return hook

    handles = [
        cnn[1].register_forward_hook(make_hook("relu1")),
        cnn[3].register_forward_hook(make_hook("relu2")),
        cnn[5].register_forward_hook(make_hook("relu3")),
    ]

    obs, _ = env.reset()
    obs_history.append((obs["floor_grid"].copy(), obs["robot_grid"].copy()))

    for t in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        # Capture happens inside this predict call:
        feat_history.append({k: v.copy() for k, v in captured.items()})
        captured.clear()

        obs, _, terminated, truncated, _ = env.step(int(action))
        obs_history.append((obs["floor_grid"].copy(), obs["robot_grid"].copy()))
        if terminated or truncated:
            break

    # We need a final feature snapshot for the very last obs too:
    with th.no_grad():
        _ = model.predict(obs, deterministic=True)
    feat_history.append({k: v.copy() for k, v in captured.items()})

    for h in handles:
        h.remove()

    return obs_history, feat_history


def sample_indices(n_steps, fractions):
    """Pick step indices to snapshot, deduped."""
    idxs = sorted({int(round(f * (n_steps - 1))) for f in fractions})
    return idxs


def plot_obs(floor, robot, t, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    im0 = axes[0].imshow(floor, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"floor_grid (t={t})\n0=unfum, 0.5=fumigated, 1.0=obstacle")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(robot, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].set_title(f"robot_grid (t={t})\nN=0.25, E=0.5, S=0.75, W=1.0")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_feature_maps(feats, layer_name, t, out_path):
    """feats shape: (32, H, W)."""
    n_filters = feats.shape[0]
    cols = 8
    rows = (n_filters + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.4))
    axes = np.atleast_2d(axes)

    # Shared color scale per layer so brightness is comparable across filters
    vmin, vmax = float(feats.min()), float(feats.max())
    norm = Normalize(vmin=vmin, vmax=vmax)

    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i < n_filters:
            ax.imshow(feats[i], cmap="inferno", norm=norm)
            ax.set_title(f"f{i}", fontsize=7)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)

    fig.suptitle(f"CNN {layer_name} feature maps (t={t})  "
                 f"min={vmin:.2f}  max={vmax:.2f}", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(exist_ok=True)

    print(f"Importing v5 from {V5_FILE} ...")
    v5 = import_v5()

    print("Building env + loading model ...")
    env = v5.GridWorld()
    policy_kwargs = dict(
        features_extractor_class=v5.GridCNNExtractor,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )

    from stable_baselines3 import PPO
    device = "mps" if th.backends.mps.is_available() else "cpu"
    print(f"  device: {device}")

    model = PPO.load(
        CHECKPOINT,
        env=env,
        custom_objects={"policy_kwargs": policy_kwargs},
        device=device,
    )
    # Hooks capture .cpu() so we don't need to move the whole model.

    print(f"Running episode (max {MAX_EPISODE_STEPS} steps) ...")
    obs_history, feat_history = run_episode(env, model, MAX_EPISODE_STEPS)
    n_steps = len(obs_history)
    print(f"  episode length: {n_steps - 1} steps")

    idxs = sample_indices(n_steps, SAMPLE_FRACTIONS)
    print(f"  sampling timesteps: {idxs}")

    for t in idxs:
        floor, robot = obs_history[t]
        plot_obs(floor, robot, t, OUT_DIR / f"obs_t{t:03d}.png")

        feats_t = feat_history[min(t, len(feat_history) - 1)]
        for layer_name, feats in feats_t.items():
            plot_feature_maps(
                feats, layer_name, t,
                OUT_DIR / f"cnn_t{t:03d}_{layer_name}.png",
            )

    print(f"Done. Wrote {len(idxs) * 4} images to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
