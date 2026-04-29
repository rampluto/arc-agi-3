import argparse
import os
import random
from datetime import datetime, timezone
from pathlib import Path

from arc_agi import Arcade, OperationMode
from arcengine import GameAction
from ppo_agent import PPOAgent, PPOConfig, frame_to_observation

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small ARC-AGI-3 starter session.")
    parser.add_argument("--game", default="ls20", help="Game id to load.")
    parser.add_argument(
        "--algorithm",
        choices=["random", "ppo"],
        default="random",
        help="Policy to run against the environment.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=25,
        help="Maximum number of random policy steps to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for random action selection and PPO initialization.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=2_000,
        help="Total timesteps to train when using PPO.",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=128,
        help="Rollout size per PPO update.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save a PPO checkpoint every N training iterations.",
    )
    parser.add_argument(
        "--list-games",
        action="store_true",
        help="List currently available environments and exit.",
    )
    parser.add_argument(
        "--recording",
        action="store_true",
        help="Save a recording for the session in ./recordings.",
    )
    return parser.parse_args()


def build_arcade() -> Arcade:
    return Arcade(
        operation_mode=OperationMode.OFFLINE,
        recordings_dir=str(PROJECT_ROOT / "recordings"),
    )


def print_games(arcade: Arcade) -> list[str]:
    environments = arcade.get_environments()
    if not environments:
        print("No environments are currently available.")
        print("Offline mode scans ./environment_files for metadata.json files.")
        print("Add a local environment such as environment_files/ls20/metadata.json.")
        return []

    names = [environment.game_id for environment in environments]
    print("Available environments:")
    for environment in environments:
        print(f"- {environment.game_id}: {environment.title}")
    return names


def choose_random_action(frame: object, rng: random.Random) -> GameAction | None:
    available_actions: list[GameAction] = []
    for action_id in getattr(frame, "available_actions", []):
        normalized_action_id = int(action_id)
        if normalized_action_id == GameAction.RESET.value:
            continue
        try:
            available_actions.append(GameAction.from_id(normalized_action_id))
        except ValueError:
            print(f"Skipping unknown action id: {normalized_action_id}")

    if not available_actions:
        return None
    return rng.choice(available_actions)


def run_random_policy(env: object, game: str, steps: int, rng: random.Random) -> None:
    frame = env.reset()
    print(f"Started game: {game}")
    print(f"Available actions after reset: {list(env.action_space)}")

    if frame is None:
        print("The environment did not return an initial frame.")
        return

    for step_idx in range(1, steps + 1):
        action = choose_random_action(frame, rng)
        if action is None:
            print(f"Stopping at step {step_idx}: no non-reset actions are currently available.")
            return

        next_frame = env.step(action)
        if next_frame is None:
            print(f"Stopping at step {step_idx}: action {action.name} returned no frame data.")
            return

        print(
            f"Step {step_idx}: chose {action.name}. "
            f"State: {next_frame.state.name}, "
            f"levels completed: {next_frame.levels_completed}"
        )
        frame = next_frame

    print(f"Finished random rollout after {steps} steps.")


def build_ppo_artifact_dir(game: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return PROJECT_ROOT / "recordings" / "ppo" / game / timestamp


def run_ppo(
    env: object,
    game: str,
    total_timesteps: int,
    rollout_steps: int,
    checkpoint_interval: int,
    seed: int,
) -> None:
    initial_frame = env.reset()
    if initial_frame is None:
        print("The environment did not return an initial frame.")
        return

    observation = frame_to_observation(initial_frame)
    trainer = PPOAgent(
        observation_dim=observation.shape[0],
        config=PPOConfig(
            total_timesteps=total_timesteps,
            rollout_steps=rollout_steps,
            checkpoint_interval=checkpoint_interval,
            seed=seed,
        ),
        artifact_dir=build_ppo_artifact_dir(game),
    )
    trainer.train(env)


def main() -> None:
    args = parse_args()
    arcade = build_arcade()
    rng = random.Random(args.seed)

    if args.list_games:
        print_games(arcade)
        return
    
    print(f"Creating env for game: {args.game}")
    env = arcade.make(args.game, save_recording=args.recording)
    if env is None:
        print(f"Unable to create environment '{args.game}'.")
        print("Offline mode only loads local files from ./environment_files.")
        print("Run `uv run python main.py --list-games` to see which local environments were discovered.")
        return

    if args.algorithm == "ppo":
        run_ppo(
            env=env,
            game=args.game,
            total_timesteps=args.total_timesteps,
            rollout_steps=args.rollout_steps,
            checkpoint_interval=args.checkpoint_interval,
            seed=args.seed,
        )
        return

    run_random_policy(env=env, game=args.game, steps=args.steps, rng=rng)


if __name__ == "__main__":
    main()
