# Урок 2: Таблица поиска параметров обучения в репозитории `Practice_1`

Расположение и значения по умолчанию проверены по исходникам проекта (`train.py`, `config.py`, `device_utils.py`) и выводу `mujoco_playground` (`PandaPickCube`, `playground==0.1.0`, `mujoco==3.5.0`, `rsl-rl-lib==5.5.2`).

## 1. Таблица поиска 4 параметров

| Параметр | Группа | Что делает | Где расположен и значение по умолчанию | Где и как переопределить |
| :--- | :--- | :--- | :--- | :--- |
| `num_envs` | Параметры среды (масштаб обучения) | Задаёт число параллельно симулируемых копий среды `PandaPickCube` на GPU/CPU; определяет объём выборки траекторий за итерацию и дисперсию оценки градиента PPO | `train.py` (`parse_args`, `--num_envs`) и `device_utils.py` (`default_num_envs`): `None` → автовыбор `4096` на CUDA GPU (`64` на CPU/MPS) | Через флаг CLI: `python3 train.py --num_envs 2048` (или `NUM_ENVS` в `train.ipynb`) |
| `learning_rate` | Гиперпараметры алгоритма (PPO) | Начальный шаг обновления весов Actor-Critic в PPO (`schedule: "adaptive"`, `desired_kl: 0.01`) | `mujoco_playground.config.manipulation_params.rsl_rl_config("PandaPickCube")` → `cfg_dict["algorithm"]["learning_rate"] = 0.001` (`1e-3`) | В `train.py` после `cfg_dict = build_runner_cfg(...)`: `cfg_dict["algorithm"]["learning_rate"] = 3e-4` (или флагом `--learning_rate 3e-4`) |
| `max_iters` | Гиперпараметры алгоритма (цикл обучения) | Общее количество итераций цикла обучения PPO (сбор опыта и обновление весов) в `OnPolicyRunner.learn(...)` | `train.py` (`parse_args`, `--max_iters`, передаётся в `cfg_dict["max_iterations"]` и `runner.learn`): по умолчанию `1001` | Через флаг CLI: `python3 train.py --max_iters 500` (или `MAX_ITERS` в `train.ipynb`) |
| `gripper_box` | Параметры задачи и награды (`reward_config.scales`) | Вес основной компоненты награды за сближение схвата гриппера с кубиком (фаза подхода; активна с 1-го шага) | `mujoco_playground.registry.get_default_config("PandaPickCube")` (`pick.py`) → `env_cfg.reward_config.scales.gripper_box = 4.0` | В `train.py` до `registry.load(ENV_NAME, config=env_cfg)`: `env_cfg.reward_config.scales.gripper_box = <значение>` (или флагом `--gripper_box`) |

## 2. Все веса функции награды `env_cfg.reward_config.scales`

Фактический вывод `dict(registry.get_default_config('PandaPickCube').reward_config.scales)`:

```python
{
    "box_target": 8.0,
    "gripper_box": 4.0,
    "no_floor_collision": 0.25,
    "robot_target_qpos": 0.3,
}
```

| Компонента | Дефолтный вес | Тип компоненты | Физический смысл |
| :--- | :---: | :--- | :--- |
| `gripper_box` | 4.0 | Основная | Сближение гриппера с кубиком (активна на каждом шаге) |
| `box_target` | 8.0 | Основная | Перемещение кубика к целевой точке (включается после первого касания куба `< 0.012 м`) |
| `no_floor_collision` | 0.25 | Вспомогательная (safety) | Поощрение отсутствия контакта манипулятора со столом |
| `robot_target_qpos` | 0.3 | Вспомогательная (регуляризация) | Удержание углов суставов близко к стартовой позе |

## 3. Полный конфиг PPO (`manipulation_params.rsl_rl_config("PandaPickCube")`)

```python
{
    "algorithm": {
        "class_name": "PPO",
        "clip_param": 0.2,
        "desired_kl": 0.01,
        "entropy_coef": 0.01,
        "gamma": 0.97,
        "lam": 0.95,
        "learning_rate": 0.001,
        "max_grad_norm": 1.0,
        "num_learning_epochs": 4,
        "num_mini_batches": 8,
        "schedule": "adaptive",
        "use_clipped_value_loss": True,
        "value_loss_coef": 1.0,
    },
    "empirical_normalization": True,
    "num_steps_per_env": 40,
    "policy": {
        "activation": "elu",
        "actor_hidden_dims": [512, 256, 128],
        "class_name": "ActorCritic",
        "critic_hidden_dims": [512, 256, 128],
        "init_noise_std": 1.0,
    },
    "runner_class_name": "OnPolicyRunner",
    "save_interval": 50,
    "seed": 1,
}
```

## 4. Привязка параметров к RL-циклу и data pipeline

- `num_envs` → Среда (Environment): масштаб параллельного сбора траекторий за итерацию.
- `gripper_box`, `box_target`, `no_floor_collision`, `robot_target_qpos` → Задача / Функция награды (Task & Reward): целевой сигнал, который оптимизирует политика.
- `learning_rate`, `max_iters` → Алгоритм обучения (PPO / Training Loop): скорость и длительность обновления весов Actor-Critic.
- В data pipeline (`сбор данных → датасет → обучение модели → обновление поведения`) настройка конфигурации и перезапуск `train.py` относятся к этапу «Обучение модели», а проверка чекпоинта в `inference.py` — к этапу «Обновление поведения системы».
