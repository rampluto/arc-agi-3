# ARC-AGI-3 Local Starter

This directory is set up as a local starter project for the official ARC Prize `arc-agi` toolkit.

The current `arc-agi` package does not bundle offline games like `ls20`. Offline mode works only after you place local environment files under `./environment_files`.

## What is configured

- Python `3.12` via `.python-version`
- A local virtual environment in `.venv`
- The official `arc-agi` package managed by `uv`
- A small CLI starter in `main.py`
- A separate PPO implementation in `ppo_agent.py`

## Quick start

1. Activate the virtual environment if you want an interactive shell:

```bash
source .venv/bin/activate
```

2. List any local environments you have added:

```bash
uv run python main.py --list-games
```

3. Run a game:

```bash
uv run python main.py --game ls20
```

This runs a seeded random policy for up to 25 steps by default.

4. Train with PPO:

```bash
uv run python main.py --game ls20 --algorithm ppo --total-timesteps 5000
```

Add `--recording` to save environment transitions while training:

```bash
uv run python main.py --game ls20 --algorithm ppo --total-timesteps 5000 --recording
```

## Local-only behavior

This starter always runs in `offline` mode and only loads environments from `./environment_files`.

## Local environments

Place local ARC-AGI-3 environment folders under `./environment_files`. The toolkit recursively scans that directory for `metadata.json`.

The docs snippet:

```python
from arc_agi import Arcade, OperationMode

arc = Arcade(operation_mode=OperationMode.OFFLINE)
env = arc.make("ls20", render_mode="terminal")
```

still depends on local files being present. With the currently installed package, `ls20` is not included automatically, so the snippet fails until you add the offline environment yourself.

At minimum, each local environment needs:

- a folder under `environment_files/`
- a `metadata.json` file with the environment `game_id`
- a `class_name` in that metadata
- a Python file matching that class name, such as `ls20.py` or `LS20.py`

Once those files exist, these commands will work:

```bash
uv run python main.py --list-games
uv run python main.py --game ls20
uv run python main.py --game ls20 --steps 50 --seed 7
uv run python main.py --game ls20 --algorithm ppo --total-timesteps 5000
```

## PPO notes

`ppo_agent.py` keeps the PPO logic separate from `main.py`. The implementation is intentionally lightweight and uses:

- flattened frame pixels plus a few scalar features as observations
- valid-action masking from `frame.available_actions`
- a simple reward based on `levels_completed`, with terminal win/loss bonus shaping
- clipped PPO updates with a linear policy and linear value head
- checkpoint and training-metrics saving under `recordings/ppo/<game>/<timestamp>/`

You can tune PPO from the CLI:

```bash
uv run python main.py --game ls20 --algorithm ppo --total-timesteps 10000 --rollout-steps 256 --checkpoint-interval 5 --seed 7
```

When `--recording` is enabled, you get both:

- ARC environment recordings in `recordings/<scorecard_id>/...jsonl`
- PPO artifacts in `recordings/ppo/<game>/<timestamp>/`

## Useful commands

```bash
uv sync
uv run python main.py --list-games
uv run python main.py --game ls20 --recording
uv run python main.py --game ls20 --steps 50 --seed 7
uv run python main.py --game ls20 --algorithm ppo --total-timesteps 5000
```
