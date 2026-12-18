"""Скрипт последовательного запуска экспериментов Практики 2 (PandaPickCube, RSL-RL PPO).

Последовательно запускает все 5 экспериментов в изолированных подпроцессах
(чтобы полностью освобождать GPU/XLA память между запусками), поддерживает
автоматическое возобновление с последнего чекпоинта при обрыве сессии Colab,
выполняет инференс на 10 эпизодах с записью видео, извлекает кривые из
TensorBoard, строит сравнительные графики и упаковывает компактный архив
артефактов.

Запуск (например, в Google Colab с примонтированным Google Drive):
    python3 run_practice2.py --work_dir /content/drive/MyDrive/practice_2_logs
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class ExperimentSpec:
    name: str
    lesson: str
    max_iters: int = 1001
    num_envs: Optional[int] = None
    save_interval: int = 50
    seed: int = 1
    reward_overrides: Dict[str, float] = field(default_factory=dict)
    learning_rate: Optional[float] = None
    code_change_desc: str = "—"


EXPERIMENTS: List[ExperimentSpec] = [
    ExperimentSpec(
        name="baseline",
        lesson="Урок 3 (Baseline)",
        max_iters=1001,
        code_change_desc="—",
    ),
    ExperimentSpec(
        name="max_iters_500",
        lesson="Урок 4 (Масштаб: max_iters=500)",
        max_iters=500,
        code_change_desc="— (CLI: --max_iters 500)",
    ),
    ExperimentSpec(
        name="box_target_strong",
        lesson="Урок 5 (Опыт A: box_target ×5)",
        max_iters=1001,
        reward_overrides={"box_target": 40.0},
        code_change_desc="env_cfg.reward_config.scales.box_target = 40.0",
    ),
    ExperimentSpec(
        name="qpos_strong",
        lesson="Урок 5 (Опыт B: robot_target_qpos ×100)",
        max_iters=1001,
        reward_overrides={"robot_target_qpos": 30.0},
        code_change_desc="env_cfg.reward_config.scales.robot_target_qpos = 30.0",
    ),
    ExperimentSpec(
        name="no_floor_collision_x10",
        lesson="Урок 7 (Самостоятельный: no_floor_collision ×10)",
        max_iters=1001,
        reward_overrides={"no_floor_collision": 2.5},
        code_change_desc="env_cfg.reward_config.scales.no_floor_collision = 2.5",
    ),
]


def find_checkpoints(exp_dir: str) -> List[Tuple[int, str]]:
    """Возвращает отсортированный список (iteration, path) всех model_*.pt."""
    found: List[Tuple[int, str]] = []
    for path in glob.glob(os.path.join(exp_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", os.path.basename(path))
        if m:
            found.append((int(m.group(1)), path))
    found.sort(key=lambda x: x[0])
    return found


def build_train_cmd(
    spec: ExperimentSpec,
    log_root: str,
    resume_ckpt: Optional[str] = None,
    iters_override: Optional[int] = None,
    num_envs_override: Optional[int] = None,
) -> List[str]:
    cmd = [
        sys.executable,
        "-u",
        "train.py",
        "--exp_name",
        spec.name,
        "--log_root",
        log_root,
        "--max_iters",
        str(iters_override if iters_override is not None else spec.max_iters),
        "--save_interval",
        str(spec.save_interval),
        "--seed",
        str(spec.seed),
    ]
    effective_num_envs = num_envs_override if num_envs_override is not None else spec.num_envs
    if effective_num_envs is not None:
        cmd.extend(["--num_envs", str(effective_num_envs)])
    for k, v in spec.reward_overrides.items():
        cmd.extend([f"--{k}", str(v)])
    if spec.learning_rate is not None:
        cmd.extend(["--learning_rate", str(spec.learning_rate)])
    if resume_ckpt is not None:
        cmd.extend(["--resume", resume_ckpt])
    return cmd


def run_streaming(
    cmd: List[str],
    log_file: str,
    env: Dict[str, str],
    print_every_iter: int = 25,
    append: bool = True,
) -> Tuple[int, float]:
    """Запускает процесс, пишет весь вывод в log_file и печатает ключевые строки в stdout."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    t0 = time.time()
    mode = "a" if (append and os.path.exists(log_file)) else "w"
    with open(log_file, mode, encoding="utf-8", errors="replace") as lf:
        lf.write(f"\n=== CMD: {' '.join(cmd)} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
        )
        assert proc.stdout is not None
        last_iter_seen = -1
        for raw_line in proc.stdout:
            lf.write(raw_line)
            line = raw_line.strip()
            m_it = re.search(r"Learning iteration\s+(\d+)/(\d+)", line)
            if m_it:
                cur_it = int(m_it.group(1))
                tot_it = int(m_it.group(2))
                last_iter_seen = cur_it
                if cur_it == 0 or cur_it % print_every_iter == 0 or cur_it >= tot_it - 1:
                    print(f"  [iter {cur_it}/{tot_it}] elapsed={time.time() - t0:.0f}s", flush=True)
            elif any(
                key in line
                for key in (
                    "Mean reward:",
                    "Iteration time:",
                    "Обучение завершено",
                    "reward_config.scales:",
                    "learning_rate:",
                    "Эпизод ",
                    "Итого:",
                    "Сохранение видео:",
                    "Готово!",
                    "Traceback",
                    "Error",
                    "Exception",
                )
            ):
                if "Mean reward:" in line or "Iteration time:" in line:
                    if last_iter_seen in (-1, 0) or last_iter_seen % print_every_iter == 0:
                        print(f"    {line}", flush=True)
                else:
                    print(f"  {line}", flush=True)
        rc = proc.wait()
    return rc, time.time() - t0


def parse_tfevents(exp_dir: str) -> Dict[str, List[Tuple[int, float]]]:
    """Извлекает скалярные кривые из TensorBoard events.out.tfevents.*."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(exp_dir, size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    result: Dict[str, List[Tuple[int, float]]] = {}
    for tag in tags:
        events = ea.Scalars(tag)
        # Если были перезапуски с resume, сохраняем последнее значение для каждого step
        by_step: Dict[int, float] = {}
        for ev in events:
            by_step[int(ev.step)] = float(ev.value)
        result[tag] = sorted(by_step.items(), key=lambda x: x[0])
    return result


def parse_eval_log(eval_log_path: str) -> Dict:
    """Парсит вывод inference.py --episodes 10."""
    text = open(eval_log_path, "r", encoding="utf-8", errors="replace").read()
    episodes = []
    for m in re.finditer(
        r"Эпизод\s+(\d+)/(\d+):\s+reward\s*=\s*([-0-9.]+),\s+захват:\s*([✔✘]),\s+успех:\s*([✔✘])\s*\(расстояние до цели\s*=\s*([-0-9.]+)\s*м",
        text,
    ):
        episodes.append(
            {
                "episode": int(m.group(1)),
                "reward": float(m.group(3)),
                "grasped": m.group(4) == "✔",
                "success": m.group(5) == "✔",
                "final_pos_err_m": float(m.group(6)),
            }
        )
    m_tot = re.search(
        r"Итого:\s+захватов\s+(\d+)/(\d+),\s+success rate\s*=\s*(\d+)/(\d+),\s+средняя награда\s*([-0-9.]+)",
        text,
    )
    if not m_tot:
        raise RuntimeError(f"Не удалось распарсить итоговую строку из {eval_log_path}")
    return {
        "grasps": int(m_tot.group(1)),
        "total_episodes": int(m_tot.group(2)),
        "successes": int(m_tot.group(3)),
        "sr_fraction": int(m_tot.group(3)) / int(m_tot.group(4)),
        "sr_str": f"{m_tot.group(3)}/{m_tot.group(4)}",
        "eval_mean_reward": float(m_tot.group(5)),
        "episodes": episodes,
    }


def extract_video_grid(mp4_path: str, out_png: str, title: str) -> None:
    """Извлекает 4 ключевых кадра из первого эпизода eval.mp4 и сохраняет коллаж 2x2."""
    import imageio.v3 as iio
    import matplotlib.pyplot as plt
    import numpy as np

    target_idxs = [0, 20, 45, 70]
    collected = {}
    last_frame = None
    last_idx = -1
    for idx, frame in enumerate(iio.imiter(mp4_path)):
        last_frame = frame
        last_idx = idx
        if idx in target_idxs:
            collected[idx] = np.asarray(frame)
        if idx >= target_idxs[-1]:
            break
    if last_frame is None:
        return
    chosen = [(i, collected.get(i, np.asarray(last_frame))) for i in target_idxs]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    for ax, (idx, img) in zip(axes.flat, chosen):
        ax.imshow(img)
        ax.set_title(f"Frame {min(idx, last_idx)}", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=120)
    plt.close(fig)


def generate_plots_and_summary(work_dir: str, specs: List[ExperimentSpec]) -> Dict:
    """Собирает summary.json, curves.json и строит графики TensorBoard."""
    import matplotlib.pyplot as plt

    log_root = os.path.join(work_dir, "logs")
    plots_dir = os.path.join(work_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    summary = {"experiments": []}
    all_curves: Dict[str, Dict[str, List[Tuple[int, float]]]] = {}

    baseline_reward: Optional[float] = None
    baseline_sr: Optional[int] = None

    for spec in specs:
        exp_dir = os.path.join(log_root, spec.name)
        eval_json_path = os.path.join(exp_dir, "eval_result.json")
        train_meta_path = os.path.join(exp_dir, "train_meta.json")
        if not os.path.exists(eval_json_path):
            continue

        eval_res = json.load(open(eval_json_path, "r", encoding="utf-8"))
        train_meta = json.load(open(train_meta_path, "r", encoding="utf-8")) if os.path.exists(train_meta_path) else {}
        curves = parse_tfevents(exp_dir)
        all_curves[spec.name] = curves

        # Ищем тег mean_reward в TensorBoard (Train/mean_reward)
        reward_tag = None
        for candidate in ("Train/mean_reward", "Mean/reward"):
            if candidate in curves and curves[candidate]:
                reward_tag = candidate
                break
        if reward_tag is None:
            for tag in curves:
                if "reward" in tag.lower() and "episode" not in tag.lower():
                    reward_tag = tag
                    break

        final_mean_reward = curves[reward_tag][-1][1] if reward_tag else train_meta.get("final_mean_reward")
        max_mean_reward = max(v for _, v in curves[reward_tag]) if reward_tag else final_mean_reward

        if spec.name == "baseline":
            baseline_reward = final_mean_reward
            baseline_sr = eval_res["successes"]

        delta_reward_abs = (
            None if (baseline_reward is None or final_mean_reward is None) else final_mean_reward - baseline_reward
        )
        delta_reward_pct = (
            None
            if (baseline_reward is None or not baseline_reward or final_mean_reward is None)
            else 100.0 * (final_mean_reward - baseline_reward) / abs(baseline_reward)
        )
        delta_sr = None if baseline_sr is None else eval_res["successes"] - baseline_sr

        summary["experiments"].append(
            {
                "name": spec.name,
                "lesson": spec.lesson,
                "code_change": spec.code_change_desc,
                "command": train_meta.get("command", ""),
                "max_iters": spec.max_iters,
                "num_envs": train_meta.get("num_envs"),
                "checkpoint_used": eval_res.get("checkpoint_used"),
                "train_wall_time_sec": train_meta.get("wall_time_sec"),
                "final_mean_reward": final_mean_reward,
                "max_mean_reward": max_mean_reward,
                "delta_mean_reward_abs": delta_reward_abs,
                "delta_mean_reward_pct": delta_reward_pct,
                "sr_successes": eval_res["successes"],
                "sr_total": eval_res["total_episodes"],
                "sr_str": eval_res["sr_str"],
                "delta_sr": delta_sr,
                "grasps": eval_res["grasps"],
                "eval_mean_reward": eval_res["eval_mean_reward"],
                "mean_final_pos_err_m": (
                    sum(e["final_pos_err_m"] for e in eval_res["episodes"]) / len(eval_res["episodes"])
                    if eval_res.get("episodes")
                    else None
                ),
                "reward_tag": reward_tag,
                "available_tags": sorted(curves.keys()),
            }
        )

    # 1. Общий график Train/mean_reward всех экспериментов (как в TensorBoard)
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = {
        "baseline": "#1f77b4",
        "max_iters_500": "#ff7f0e",
        "box_target_strong": "#2ca02c",
        "qpos_strong": "#d62728",
        "no_floor_collision_x10": "#9467bd",
    }
    for exp_item in summary["experiments"]:
        name = exp_item["name"]
        tag = exp_item["reward_tag"]
        if tag and name in all_curves and all_curves[name].get(tag):
            xs = [s for s, _ in all_curves[name][tag]]
            ys = [v for _, v in all_curves[name][tag]]
            label = f"{name} (end={ys[-1]:.1f}, SR={exp_item['sr_str']})"
            ax.plot(xs, ys, label=label, linewidth=2.0, color=colors.get(name))
    ax.set_title("PandaPickCube (RSL-RL PPO): Train/mean_reward across all 5 experiments", fontsize=13)
    ax.set_xlabel("Learning iteration", fontsize=11)
    ax.set_ylabel("Mean reward", fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "tensorboard_all_runs.png"), dpi=140)
    plt.close(fig)

    # 2. Отдельный график сравнения baseline vs max_iters_500 (Урок 4)
    if "baseline" in all_curves and "max_iters_500" in all_curves:
        fig, ax = plt.subplots(figsize=(9, 5))
        for name in ("baseline", "max_iters_500"):
            tag = next((e["reward_tag"] for e in summary["experiments"] if e["name"] == name), None)
            if tag and all_curves[name].get(tag):
                xs = [s for s, _ in all_curves[name][tag]]
                ys = [v for _, v in all_curves[name][tag]]
                ax.plot(xs, ys, label=name, linewidth=2.0, color=colors.get(name))
        ax.set_title("Урок 4: baseline (1001 iters) vs max_iters_500 (500 iters)", fontsize=12)
        ax.set_xlabel("Learning iteration")
        ax.set_ylabel("Mean reward")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "lesson4_scale_comparison.png"), dpi=140)
        plt.close(fig)

    # 3. Столбчатая диаграмма mean_reward vs SR (демонстрация Reward Hacking в Уроке 5)
    if summary["experiments"]:
        names = [e["name"] for e in summary["experiments"]]
        rewards = [e["final_mean_reward"] or 0.0 for e in summary["experiments"]]
        srs = [100.0 * e["sr_successes"] / max(1, e["sr_total"]) for e in summary["experiments"]]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        bar_colors = [colors.get(n, "#555555") for n in names]
        ax1.bar(names, rewards, color=bar_colors)
        ax1.set_title("Final Train mean_reward (Optimization Metric)")
        ax1.set_ylabel("mean_reward")
        ax1.tick_params(axis="x", rotation=22)
        ax1.grid(axis="y", alpha=0.3)
        for i, v in enumerate(rewards):
            ax1.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)

        ax2.bar(names, srs, color=bar_colors)
        ax2.set_title("Success Rate on 10 episodes (Task Metric)")
        ax2.set_ylabel("Success Rate (%)")
        ax2.set_ylim(0, 115)
        ax2.tick_params(axis="x", rotation=22)
        ax2.grid(axis="y", alpha=0.3)
        for i, (e, v) in enumerate(zip(summary["experiments"], srs)):
            ax2.text(i, v + 2, f"{e['sr_str']} ({v:.0f}%)", ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "reward_vs_sr_comparison.png"), dpi=140)
        plt.close(fig)

    with open(os.path.join(work_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(work_dir, "curves.json"), "w", encoding="utf-8") as f:
        json.dump(all_curves, f)
    return summary


def build_bundle(work_dir: str, specs: List[ExperimentSpec]) -> str:
    """Упаковывает компактный архив артефактов для переноса в Git-репозиторий."""
    bundle_path = os.path.join(work_dir, "practice2_bundle.zip")
    log_root = os.path.join(work_dir, "logs")
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for top_file in ("summary.json", "curves.json"):
            p = os.path.join(work_dir, top_file)
            if os.path.exists(p):
                zf.write(p, top_file)
        for folder in ("plots", "frames"):
            fdir = os.path.join(work_dir, folder)
            if os.path.isdir(fdir):
                for root, _, files in os.walk(fdir):
                    for fn in files:
                        fp = os.path.join(root, fn)
                        zf.write(fp, os.path.relpath(fp, work_dir))
        for spec in specs:
            exp_dir = os.path.join(log_root, spec.name)
            if not os.path.isdir(exp_dir):
                continue
            # Все лёгкие файлы (config.json, env_reward_scales.json, tfevents, train/eval logs & json)
            for fn in os.listdir(exp_dir):
                fp = os.path.join(exp_dir, fn)
                if not os.path.isfile(fp):
                    continue
                if fn.startswith("events.out.tfevents.") or fn.endswith((".json", ".log")):
                    zf.write(fp, os.path.join("logs", spec.name, fn))
            # Финальный чекпоинт (~4.8 МБ) для воспроизводимости
            ckpts = find_checkpoints(exp_dir)
            if ckpts:
                last_ckpt = ckpts[-1][1]
                zf.write(last_ckpt, os.path.join("logs", spec.name, os.path.basename(last_ckpt)))
    size_mb = os.path.getsize(bundle_path) / (1024 * 1024)
    print(f"[BUNDLE] Updated {bundle_path} ({size_mb:.2f} MB)", flush=True)
    return bundle_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Последовательный прогон всех 5 экспериментов Практики 2")
    parser.add_argument(
        "--work_dir",
        type=str,
        default="/content/drive/MyDrive/practice_2_logs",
        help="Каталог хранения логов и артефактов (по умолчанию Google Drive)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Запустить только указанные эксперименты через запятую (например: baseline,max_iters_500)",
    )
    parser.add_argument(
        "--num_envs",
        type=int,
        default=None,
        help="Глобальное переопределение num_envs для всех прогонов (например, при OOM)",
    )
    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    log_root = os.path.join(work_dir, "logs")
    frames_dir = os.path.join(work_dir, "frames")
    os.makedirs(log_root, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    selected_names = set(args.only.split(",")) if args.only else None
    specs = [s for s in EXPERIMENTS if selected_names is None or s.name in selected_names]

    print(f"=== Practice 2 Runner | work_dir={work_dir} | runs={[s.name for s in specs]} ===", flush=True)

    for spec in specs:
        exp_dir = os.path.join(log_root, spec.name)
        os.makedirs(exp_dir, exist_ok=True)
        eval_json_path = os.path.join(exp_dir, "eval_result.json")
        train_meta_path = os.path.join(exp_dir, "train_meta.json")

        if os.path.exists(eval_json_path):
            print(f"\n[SKIP] {spec.name}: уже завершён и оценён ({eval_json_path})", flush=True)
            continue

        print(f"\n============================================================", flush=True)
        print(f"  ЭКСПЕРИМЕНТ: {spec.name} ({spec.lesson})", flush=True)
        print(f"============================================================", flush=True)

        # Проверка, нужно ли обучать или продолжать с чекпоинта
        ckpts = find_checkpoints(exp_dir)
        last_iter = ckpts[-1][0] if ckpts else -1
        target_min_ckpt = ((spec.max_iters - 1) // spec.save_interval) * spec.save_interval
        train_done = os.path.exists(train_meta_path) and last_iter >= target_min_ckpt

        if not train_done:
            resume_ckpt = ckpts[-1][1] if (ckpts and last_iter > 0) else None
            remaining_iters = spec.max_iters if resume_ckpt is None else max(1, spec.max_iters - last_iter)
            cmd = build_train_cmd(
                spec,
                log_root=log_root,
                resume_ckpt=resume_ckpt,
                iters_override=remaining_iters,
                num_envs_override=args.num_envs,
            )
            print(f"[TRAIN] Запуск: {' '.join(cmd)}", flush=True)
            rc, elapsed = run_streaming(cmd, os.path.join(exp_dir, "train.log"), env=env, print_every_iter=25, append=True)
            if rc != 0:
                raise RuntimeError(f"Обучение {spec.name} завершилось с кодом {rc}")

            # Суммируем wall_time если было возобновление
            prev_wall = 0.0
            if os.path.exists(train_meta_path):
                prev_wall = float(json.load(open(train_meta_path, "r", encoding="utf-8")).get("wall_time_sec", 0.0))

            # Извлекаем реальный final_mean_reward из train.log
            tlog = open(os.path.join(exp_dir, "train.log"), "r", encoding="utf-8", errors="replace").read()
            m_rews = re.findall(r"Mean reward:\s*([-0-9.]+)", tlog)
            final_rew = float(m_rews[-1]) if m_rews else None

            display_cmd = " ".join(build_train_cmd(spec, log_root="logs", num_envs_override=args.num_envs))
            train_meta = {
                "name": spec.name,
                "command": display_cmd,
                "max_iters": spec.max_iters,
                "num_envs": args.num_envs if args.num_envs is not None else (spec.num_envs or 4096),
                "wall_time_sec": round(prev_wall + elapsed, 1),
                "final_mean_reward": final_rew,
                "resumed_from": resume_ckpt,
            }
            with open(train_meta_path, "w", encoding="utf-8") as f:
                json.dump(train_meta, f, indent=2, ensure_ascii=False)
            print(f"[TRAIN DONE] {spec.name}: wall={train_meta['wall_time_sec']}s, mean_reward={final_rew}", flush=True)
        else:
            print(f"[TRAIN SKIP] {spec.name}: чекпоинт model_{last_iter}.pt уже готов", flush=True)

        # Инференс на 10 эпизодах с записью видео
        ckpts = find_checkpoints(exp_dir)
        if not ckpts:
            raise RuntimeError(f"После обучения {spec.name} не найдено ни одного чекпоинта в {exp_dir}")
        last_ckpt = ckpts[-1][1]
        mp4_path = os.path.join(exp_dir, "eval.mp4")
        eval_log_path = os.path.join(exp_dir, "eval.log")
        eval_cmd = [
            sys.executable,
            "-u",
            "inference.py",
            "--checkpoint",
            last_ckpt,
            "--episodes",
            "10",
            "--seed",
            "42",
            "--record",
            mp4_path,
        ]
        print(f"[EVAL] Запуск инференса: {' '.join(eval_cmd)}", flush=True)
        rc, eval_elapsed = run_streaming(eval_cmd, eval_log_path, env=env, print_every_iter=1, append=False)
        if rc != 0:
            raise RuntimeError(f"Инференс {spec.name} завершился с кодом {rc}")

        eval_res = parse_eval_log(eval_log_path)
        eval_res["checkpoint_used"] = os.path.basename(last_ckpt)
        eval_res["eval_wall_time_sec"] = round(eval_elapsed, 1)
        with open(eval_json_path, "w", encoding="utf-8") as f:
            json.dump(eval_res, f, indent=2, ensure_ascii=False)
        print(
            f"[EVAL DONE] {spec.name}: SR={eval_res['sr_str']}, grasps={eval_res['grasps']}/10, "
            f"eval_reward={eval_res['eval_mean_reward']:.2f}",
            flush=True,
        )

        # Коллаж 4 ключевых кадров поведения из eval.mp4
        if os.path.exists(mp4_path):
            extract_video_grid(
                mp4_path,
                os.path.join(frames_dir, f"{spec.name}_frames.png"),
                title=f"{spec.name} — SR={eval_res['sr_str']}, grasps={eval_res['grasps']}/10",
            )

        # Промежуточное обновление сводки и архива после каждого эксперимента!
        generate_plots_and_summary(work_dir, EXPERIMENTS)
        build_bundle(work_dir, EXPERIMENTS)

    summary = generate_plots_and_summary(work_dir, EXPERIMENTS)
    build_bundle(work_dir, EXPERIMENTS)
    print("\n=== ALL REQUESTED EXPERIMENTS FINISHED ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
