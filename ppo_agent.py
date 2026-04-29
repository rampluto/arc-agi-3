from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from arcengine import GameAction
from arcengine.enums import GameState


ACTION_IDS = tuple(
    action.value for action in GameAction if action != GameAction.RESET
)


@dataclass
class PPOConfig:
    total_timesteps: int = 2_000
    rollout_steps: int = 128
    update_epochs: int = 4
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    step_penalty: float = 0.01
    win_bonus: float = 10.0
    lose_penalty: float = 10.0
    seed: int = 0
    checkpoint_interval: int = 10


@dataclass
class TransitionBatch:
    observations: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    old_log_probs: np.ndarray
    returns: np.ndarray
    advantages: np.ndarray


def frame_to_observation(frame: object) -> np.ndarray:
    image_parts = [
        np.asarray(image, dtype=np.float32).reshape(-1) / 255.0
        for image in getattr(frame, "_frame", [])
    ]
    scalar_parts = np.asarray(
        [
            float(getattr(frame, "levels_completed", 0)),
            float(getattr(frame, "win_levels", 0)),
        ],
        dtype=np.float32,
    )
    if image_parts:
        return np.concatenate([*image_parts, scalar_parts]).astype(np.float32)
    return scalar_parts


def normalize_observation(observation: np.ndarray, target_dim: int) -> np.ndarray:
    normalized = np.zeros(target_dim, dtype=np.float32)
    limit = min(target_dim, int(observation.shape[0]))
    if limit > 0:
        normalized[:limit] = observation[:limit]
    return normalized


def valid_action_mask(frame: object) -> np.ndarray:
    mask = np.zeros(len(ACTION_IDS), dtype=np.float32)
    available = {int(action_id) for action_id in getattr(frame, "available_actions", [])}
    for idx, action_id in enumerate(ACTION_IDS):
        if action_id in available:
            mask[idx] = 1.0
    return mask


def compute_reward(previous_frame: object, next_frame: object, config: PPOConfig) -> float:
    reward = float(
        getattr(next_frame, "levels_completed", 0)
        - getattr(previous_frame, "levels_completed", 0)
    )
    reward -= config.step_penalty
    state = getattr(next_frame, "state", None)
    if state == GameState.WIN:
        reward += config.win_bonus
    elif state == GameState.GAME_OVER:
        reward -= config.lose_penalty
    return reward


def is_terminal(frame: object) -> bool:
    return getattr(frame, "state", None) in {GameState.WIN, GameState.GAME_OVER}


class PPOAgent:
    def __init__(
        self,
        observation_dim: int,
        config: PPOConfig,
        artifact_dir: str | Path | None = None,
    ) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        self.observation_dim = observation_dim
        scale = 0.01
        self.policy_weights = self.rng.normal(
            0.0, scale, size=(observation_dim, len(ACTION_IDS))
        ).astype(np.float32)
        self.policy_bias = np.zeros(len(ACTION_IDS), dtype=np.float32)
        self.value_weights = self.rng.normal(
            0.0, scale, size=(observation_dim,)
        ).astype(np.float32)
        self.value_bias = np.float32(0.0)
        self.metrics_path = (
            self.artifact_dir / "training_metrics.jsonl"
            if self.artifact_dir is not None
            else None
        )
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, name: str, extra: dict[str, float | int] | None = None) -> Path | None:
        if self.artifact_dir is None:
            return None
        checkpoint_path = self.artifact_dir / f"{name}.npz"
        payload: dict[str, np.ndarray] = {
            "policy_weights": self.policy_weights,
            "policy_bias": self.policy_bias,
            "value_weights": self.value_weights,
            "value_bias": np.asarray([self.value_bias], dtype=np.float32),
        }
        if extra:
            for key, value in extra.items():
                payload[key] = np.asarray([value], dtype=np.float32)
        np.savez(checkpoint_path, **payload)
        return checkpoint_path

    def append_metrics(self, metrics: dict[str, float | int]) -> None:
        if self.metrics_path is None:
            return
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metrics": metrics,
        }
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event))
            handle.write("\n")

    def _masked_probs(self, observation: np.ndarray, mask: np.ndarray) -> np.ndarray:
        observation = normalize_observation(observation, self.observation_dim)
        logits = observation @ self.policy_weights + self.policy_bias
        masked_logits = np.where(mask > 0.0, logits, -1e9)
        shifted = masked_logits - np.max(masked_logits)
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.clip(np.sum(exp_logits), a_min=1e-8, a_max=None)
        return probs.astype(np.float32)

    def value(self, observation: np.ndarray) -> float:
        observation = normalize_observation(observation, self.observation_dim)
        return float(observation @ self.value_weights + self.value_bias)

    def select_action(
        self, observation: np.ndarray, mask: np.ndarray
    ) -> tuple[GameAction | None, int, float]:
        if mask.sum() <= 0:
            return None, -1, 0.0
        probs = self._masked_probs(observation, mask)
        action_index = int(self.rng.choice(len(ACTION_IDS), p=probs))
        action_id = ACTION_IDS[action_index]
        action = GameAction.from_id(action_id)
        log_prob = float(np.log(np.clip(probs[action_index], a_min=1e-8, a_max=None)))
        return action, action_index, log_prob

    def _compute_advantages(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
        last_value: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for idx in range(len(rewards) - 1, -1, -1):
            next_value = last_value if idx == len(rewards) - 1 else values[idx + 1]
            non_terminal = 1.0 - dones[idx]
            delta = rewards[idx] + self.config.gamma * next_value * non_terminal - values[idx]
            gae = delta + self.config.gamma * self.config.gae_lambda * non_terminal * gae
            advantages[idx] = gae
        returns = advantages + values
        return advantages, returns

    def collect_rollout(self, env: object) -> tuple[TransitionBatch | None, dict[str, float]]:
        frame = env.reset()
        if frame is None:
            return None, {"episodes": 0.0, "avg_return": 0.0}

        observations: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        actions: list[int] = []
        rewards: list[float] = []
        dones: list[float] = []
        values: list[float] = []
        old_log_probs: list[float] = []
        episode_returns: list[float] = []
        episode_return = 0.0

        for _ in range(self.config.rollout_steps):
            observation = normalize_observation(
                frame_to_observation(frame),
                self.observation_dim,
            )
            mask = valid_action_mask(frame)
            action, action_index, log_prob = self.select_action(observation, mask)
            if action is None:
                break

            next_frame = env.step(action)
            if next_frame is None:
                break

            reward = compute_reward(frame, next_frame, self.config)
            done = float(is_terminal(next_frame))

            observations.append(observation)
            masks.append(mask)
            actions.append(action_index)
            rewards.append(reward)
            dones.append(done)
            values.append(self.value(observation))
            old_log_probs.append(log_prob)

            episode_return += reward
            frame = next_frame

            if done:
                episode_returns.append(episode_return)
                episode_return = 0.0
                reset_frame = env.reset()
                if reset_frame is None:
                    break
                frame = reset_frame

        if not observations:
            return None, {"episodes": 0.0, "avg_return": 0.0}

        if episode_return != 0.0:
            episode_returns.append(episode_return)

        last_value = 0.0 if is_terminal(frame) else self.value(
            normalize_observation(frame_to_observation(frame), self.observation_dim)
        )
        advantages, returns = self._compute_advantages(
            rewards=np.asarray(rewards, dtype=np.float32),
            values=np.asarray(values, dtype=np.float32),
            dones=np.asarray(dones, dtype=np.float32),
            last_value=last_value,
        )
        advantages = (advantages - advantages.mean()) / np.clip(
            advantages.std(), a_min=1e-8, a_max=None
        )

        batch = TransitionBatch(
            observations=np.vstack(observations).astype(np.float32),
            masks=np.vstack(masks).astype(np.float32),
            actions=np.asarray(actions, dtype=np.int64),
            old_log_probs=np.asarray(old_log_probs, dtype=np.float32),
            returns=returns.astype(np.float32),
            advantages=advantages.astype(np.float32),
        )
        metrics = {
            "episodes": float(len(episode_returns)),
            "avg_return": float(np.mean(episode_returns)) if episode_returns else 0.0,
        }
        return batch, metrics

    def update(self, batch: TransitionBatch) -> dict[str, float]:
        observations = batch.observations
        masks = batch.masks
        actions = batch.actions
        old_log_probs = batch.old_log_probs
        returns = batch.returns
        advantages = batch.advantages
        batch_size = max(1, len(observations))

        actor_loss_value = 0.0
        critic_loss_value = 0.0

        for _ in range(self.config.update_epochs):
            logits = observations @ self.policy_weights + self.policy_bias
            masked_logits = np.where(masks > 0.0, logits, -1e9)
            shifted = masked_logits - np.max(masked_logits, axis=1, keepdims=True)
            exp_logits = np.exp(shifted) * masks
            probs = exp_logits / np.clip(
                exp_logits.sum(axis=1, keepdims=True), a_min=1e-8, a_max=None
            )

            chosen_probs = probs[np.arange(batch_size), actions]
            log_probs = np.log(np.clip(chosen_probs, a_min=1e-8, a_max=None))
            ratios = np.exp(log_probs - old_log_probs)

            unclipped = ratios * advantages
            clipped = np.clip(
                ratios,
                1.0 - self.config.clip_epsilon,
                1.0 + self.config.clip_epsilon,
            ) * advantages
            actor_loss_value = float(-np.mean(np.minimum(unclipped, clipped)))

            one_hot_actions = np.zeros_like(probs)
            one_hot_actions[np.arange(batch_size), actions] = 1.0

            clipped_region = ((advantages >= 0.0) & (ratios > 1.0 + self.config.clip_epsilon)) | (
                (advantages < 0.0) & (ratios < 1.0 - self.config.clip_epsilon)
            )
            actor_coeff = np.where(clipped_region, 0.0, -(advantages * ratios))
            grad_logits = actor_coeff[:, None] * (one_hot_actions - probs)

            grad_policy_weights = observations.T @ grad_logits / batch_size
            grad_policy_bias = grad_logits.mean(axis=0)

            values = observations @ self.value_weights + self.value_bias
            value_error = values - returns
            critic_loss_value = float(0.5 * np.mean(value_error**2))

            grad_value_weights = observations.T @ value_error / batch_size
            grad_value_bias = float(np.mean(value_error))

            self.policy_weights -= self.config.learning_rate * grad_policy_weights.astype(
                np.float32
            )
            self.policy_bias -= self.config.learning_rate * grad_policy_bias.astype(np.float32)
            self.value_weights -= (
                self.config.learning_rate
                * self.config.value_coef
                * grad_value_weights.astype(np.float32)
            )
            self.value_bias -= np.float32(
                self.config.learning_rate
                * self.config.value_coef
                * grad_value_bias
            )

        return {
            "actor_loss": actor_loss_value,
            "critic_loss": critic_loss_value,
        }

    def train(self, env: object) -> None:
        timesteps = 0
        iteration = 0
        self.save_checkpoint("checkpoint_initial", {"timesteps": timesteps, "iteration": iteration})

        while timesteps < self.config.total_timesteps:
            batch, rollout_metrics = self.collect_rollout(env)
            if batch is None:
                print("PPO rollout ended before collecting any transitions.")
                return

            losses = self.update(batch)
            timesteps += len(batch.actions)
            iteration += 1
            metrics = {
                "iteration": iteration,
                "timesteps": timesteps,
                "episodes": int(rollout_metrics["episodes"]),
                "avg_return": float(rollout_metrics["avg_return"]),
                "actor_loss": float(losses["actor_loss"]),
                "critic_loss": float(losses["critic_loss"]),
            }
            self.append_metrics(metrics)
            if self.artifact_dir is not None and iteration % self.config.checkpoint_interval == 0:
                self.save_checkpoint(
                    f"checkpoint_iter_{iteration:04d}",
                    {"timesteps": timesteps, "iteration": iteration},
                )

            print(
                f"Iteration {iteration}: timesteps={timesteps}, "
                f"episodes={int(rollout_metrics['episodes'])}, "
                f"avg_return={rollout_metrics['avg_return']:.3f}, "
                f"actor_loss={losses['actor_loss']:.4f}, "
                f"critic_loss={losses['critic_loss']:.4f}"
            )

        final_checkpoint = self.save_checkpoint(
            "checkpoint_final",
            {"timesteps": timesteps, "iteration": iteration},
        )
        if final_checkpoint is not None:
            print(f"Saved PPO artifacts to {self.artifact_dir}")
