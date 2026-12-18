"""Обучение Panda PickCube с RSL-RL (PPO).

Запуск:
    python3 train.py
    python3 train.py --num_envs 4096 --max_iters 1001
    python3 train.py --exp_name my_run --resume logs/my_run/model_150.pt
"""

import argparse
import json
import os
import time
from datetime import datetime

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


class SafeFiniteEnvWrapper:
    """Защищает цикл обучения RSL-RL от редких единичных численных всплесков (NaN/Inf) в MJX."""

    def __init__(self, env):
        self._env = env
        self.sanitized_steps = 0
        self.sanitized_envs_total = 0

    def __getattr__(self, name):
        return getattr(self._env, name)

    @staticmethod
    def _sanitize_container(obj):
        if hasattr(obj, "items"):
            bad = None
            for k, v in list(obj.items()):
                if torch.is_tensor(v):
                    m = ~torch.isfinite(v)
                    if m.ndim > 1:
                        m = m.any(dim=tuple(range(1, m.ndim)))
                    bad = m if bad is None else (bad | m)
                    if bool(m.any()):
                        obj[k] = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            return obj, bad
        if torch.is_tensor(obj):
            m = ~torch.isfinite(obj)
            if m.ndim > 1:
                m = m.any(dim=tuple(range(1, m.ndim)))
            if bool(m.any()):
                obj = torch.nan_to_num(obj, nan=0.0, posinf=0.0, neginf=0.0)
            return obj, m
        return obj, None

    def get_observations(self):
        res = self._env.get_observations()
        if isinstance(res, tuple):
            obs, *rest = res
            obs, _ = self._sanitize_container(obs)
            return (obs, *rest)
        obs, _ = self._sanitize_container(res)
        return obs

    def reset(self):
        res = self._env.reset()
        if isinstance(res, tuple):
            obs, *rest = res
            obs, _ = self._sanitize_container(obs)
            return (obs, *rest)
        obs, _ = self._sanitize_container(res)
        return obs

    def step(self, actions):
        if torch.is_tensor(actions) and not bool(torch.isfinite(actions).all()):
            actions = torch.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=-1.0)
        obs, rewards, dones, extras = self._env.step(actions)
        obs, bad_obs = self._sanitize_container(obs)
        bad_rew = ~torch.isfinite(rewards) if torch.is_tensor(rewards) else None
        if bad_obs is not None and bad_rew is not None:
            bad = bad_obs | bad_rew
        else:
            bad = bad_rew if bad_rew is not None else bad_obs
        if bad is not None and bool(bad.any()):
            n_bad = int(bad.sum().item())
            self.sanitized_steps += 1
            self.sanitized_envs_total += n_bad
            if torch.is_tensor(rewards):
                rewards = torch.nan_to_num(rewards, nan=0.0, posinf=0.0, neginf=0.0)
            if torch.is_tensor(dones):
                dones = torch.where(bad, torch.ones_like(dones), dones)
            if isinstance(extras, dict):
                if "observations" in extras:
                    self._sanitize_container(extras["observations"])
                if "log" in extras and isinstance(extras["log"], dict):
                    for lk, lv in list(extras["log"].items()):
                        if torch.is_tensor(lv) and not bool(torch.isfinite(lv).all()):
                            extras["log"][lk] = torch.nan_to_num(lv, nan=0.0, posinf=0.0, neginf=0.0)
        return obs, rewards, dones, extras


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Количество итераций обучения (default: 1001)")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")
    parser.add_argument("--log_root", type=str, default="logs",
                        help="Корневая директория для логов и чекпоинтов (default: logs)")
    parser.add_argument("--gripper_box", type=float, default=None,
                        help="Переопределение env_cfg.reward_config.scales.gripper_box")
    parser.add_argument("--box_target", type=float, default=None,
                        help="Переопределение env_cfg.reward_config.scales.box_target")
    parser.add_argument("--no_floor_collision", type=float, default=None,
                        help="Переопределение env_cfg.reward_config.scales.no_floor_collision")
    parser.add_argument("--robot_target_qpos", type=float, default=None,
                        help="Переопределение env_cfg.reward_config.scales.robot_target_qpos")
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Переопределение cfg_dict['algorithm']['learning_rate']")
    return parser.parse_args()


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        # Продолжаем тот же эксперимент: берём имя из пути к чекпоинту
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join(args.log_root, exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = resolve_log_dir(args)

    print(f"Среда:            {ENV_NAME}")
    print(f"Устройство:       {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:         {args.max_iters}")
    print(f"Лог/чекпоинты:    {log_dir}")
    print()

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)

    # Переопределение весов функции награды (Уроки 5 и 7 Практики 2)
    reward_overrides = {
        "gripper_box": args.gripper_box,
        "box_target": args.box_target,
        "no_floor_collision": args.no_floor_collision,
        "robot_target_qpos": args.robot_target_qpos,
    }
    if any(v is not None for v in reward_overrides.values()):
        with env_cfg.unlocked():
            for key, value in reward_overrides.items():
                if value is not None:
                    setattr(env_cfg.reward_config.scales, key, value)

    scales_dict = {k: float(v) for k, v in env_cfg.reward_config.scales.items()}
    print(f"reward_config.scales: {scales_dict}")
    with open(os.path.join(log_dir, "env_reward_scales.json"), "w") as f:
        json.dump(scales_dict, f, indent=2)

    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    # RSL-RL 3.x Logger обращается к env.cfg, которого нет в RSLRLBraxWrapper
    brax_env.cfg = {}
    brax_env = SafeFiniteEnvWrapper(brax_env)

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval
    if args.learning_rate is not None:
        cfg_dict["algorithm"]["learning_rate"] = args.learning_rate
    print(f"learning_rate: {cfg_dict['algorithm']['learning_rate']}")

    # Сохраняем конфиг до создания runner'а (construct_algorithm делает pop на actor/critic)
    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(cfg_dict, f, indent=2, default=str)
    print(f"Конфиг сохранён: {config_path}")

    runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    t_start = time.time()
    runner.learn(
        num_learning_iterations=args.max_iters,
        init_at_random_ep_len=False,
    )
    elapsed = time.time() - t_start

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Санитизировано non-finite шагов/сред: {brax_env.sanitized_steps} / {brax_env.sanitized_envs_total}")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
