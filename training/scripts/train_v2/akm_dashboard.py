"""Real-time Rich Live terminal training dashboard & read-only monitor for PhytoSim AKM v2."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import psutil
from rich import box
from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

SPARK_CHARS = " .:-=+*#%@"


def _fmt_num(val: Any, fmt: str = ",d", default: str = "N/A") -> str:
    if val is None:
        return default
    try:
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return default
        return format(val, fmt)
    except Exception:
        return default


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or math.isinf(seconds) or math.isnan(seconds):
        return "N/A"
    s = int(seconds)
    d, s = divmod(s, 86400)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    if d > 0:
        return f"{d}d {h:02d}h {m:02d}m"
    if h > 0:
        return f"{h:02d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def _fmt_eta_date(rem_seconds: float | None) -> str:
    if rem_seconds is None or rem_seconds <= 0 or math.isinf(rem_seconds) or math.isnan(rem_seconds):
        return "N/A"
    eta_dt = datetime.now() + timedelta(seconds=float(rem_seconds))
    return eta_dt.strftime("%Y-%m-%d %H:%M")


def _sparkline(values: list[float], width: int = 34) -> str:
    if not values:
        return "N/A"
    pts = values[-width:]
    lo, hi = min(pts), max(pts)
    span = hi - lo
    if span <= 1e-9:
        return SPARK_CHARS[len(SPARK_CHARS) // 2] * len(pts)
    out = []
    for v in pts:
        idx = int((v - lo) / span * (len(SPARK_CHARS) - 1))
        idx = max(0, min(len(SPARK_CHARS) - 1, idx))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


def _mini_bar(pct: float | None, width: int = 16, fill_color: str = "cyan") -> Text:
    if pct is None or math.isnan(pct):
        return Text("N/A", style="dim")
    clamped = max(0.0, min(100.0, float(pct)))
    filled = int(round((clamped / 100.0) * width))
    color = fill_color
    if clamped >= 90.0:
        color = "red"
    elif clamped >= 75.0:
        color = "yellow"
    t = Text()
    t.append("[" + "#" * filled + "-" * (width - filled) + f"] {clamped:5.1f}%", style=color)
    return t


class HardwareMonitor:
    """Low-overhead (<1%) background sampler for GPU (nvidia-smi), CPU, RAM, and disk."""

    def __init__(self, work_dir: Path, interval: float = 1.5) -> None:
        self.work_dir = work_dir
        self.interval = max(1.0, interval)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stats: dict[str, Any] = {
            "gpu_name": "NVIDIA RTX 4050",
            "gpu_util_pct": None,
            "vram_used_mib": None,
            "vram_total_mib": None,
            "gpu_temp_c": None,
            "gpu_power_w": None,
            "cpu_pct": None,
            "ram_used_gib": None,
            "ram_total_gib": None,
            "disk_free_gib": None,
        }
        psutil.cpu_percent(interval=None)

    def start(self) -> None:
        if self._thread is not None:
            return
        self.sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="akm-hw-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample_once()

    def sample_once(self) -> None:
        snap: dict[str, Any] = dict(self._stats)
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0 and res.stdout.strip():
                parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 6:
                    snap["gpu_name"] = parts[0]
                    snap["gpu_util_pct"] = _safe_float(parts[1])
                    snap["vram_used_mib"] = _safe_float(parts[2])
                    snap["vram_total_mib"] = _safe_float(parts[3])
                    snap["gpu_temp_c"] = _safe_float(parts[4])
                    snap["gpu_power_w"] = _safe_float(parts[5])
        except Exception:
            pass

        try:
            snap["cpu_pct"] = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()
            snap["ram_used_gib"] = vm.used / (1024 ** 3)
            snap["ram_total_gib"] = vm.total / (1024 ** 3)
            du = shutil.disk_usage(self.work_dir if self.work_dir.exists() else Path("."))
            snap["disk_free_gib"] = du.free / (1024 ** 3)
        except Exception:
            pass

        with self._lock:
            self._stats = snap

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._stats)


def _safe_float(s: str) -> float | None:
    if not s or "N/A" in s or "Not Supported" in s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


class AKMDashboardRenderer:
    """Renders Rich Layout (Header, Progress Bars, Model Metrics, Hardware, Checkpoints, Events)."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.progress = Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold white]{task.description:<22}"),
            BarColumn(bar_width=None, complete_style="green", finished_style="bright_green"),
            TextColumn("[cyan]{task.percentage:>5.1f}%[/]"),
            TextColumn("[dim]{task.fields[info]}[/]"),
            expand=True,
        )
        self.task_prep = self.progress.add_task("Data Prep / Tokenize", total=100, info="N/A")
        self.task_epoch = self.progress.add_task("Current Epoch", total=100, info="N/A")
        self.task_overall = self.progress.add_task("Overall Training", total=100, info="N/A")

    def build_renderable(
        self,
        state: dict[str, Any],
        hw: dict[str, Any],
        events: list[str],
        loss_history: list[float],
    ) -> Layout:
        status = str(state.get("status", "UNKNOWN"))
        status_color = {
            "RUNNING": "green",
            "PREPARING": "cyan",
            "VALIDATING": "cyan",
            "PAUSED": "yellow",
            "INTERRUPTED": "yellow",
            "COMPLETED": "bright_green",
            "FAILED": "red",
            "IDLE": "yellow",
        }.get(status, "white")

        # Update progress bars safely from measured state
        prep_done = float(state.get("prep_docs_done") or 0)
        prep_total = float(state.get("prep_docs_total") or 0)
        if prep_total > 0:
            self.progress.update(
                self.task_prep,
                completed=min(prep_done, prep_total),
                total=prep_total,
                info=f"{int(prep_done):,}/{int(prep_total):,} docs ({state.get('prep_shard', 'N/A')})",
            )
        else:
            self.progress.update(self.task_prep, completed=0, total=100, info=str(state.get("prep_status", "N/A")))

        ep_tok = float(state.get("epoch_tokens_done") or 0)
        ep_tot = float(state.get("epoch_tokens_total") or 0)
        if ep_tot > 0:
            self.progress.update(
                self.task_epoch,
                completed=min(ep_tok, ep_tot),
                total=ep_tot,
                info=f"{int(ep_tok):,}/{int(ep_tot):,} tok",
            )
        else:
            self.progress.update(self.task_epoch, completed=0, total=100, info="waiting")

        tot_done = float(state.get("total_tokens_done") or 0)
        tot_plan = float(state.get("total_tokens_planned") or 0)
        if tot_plan > 0:
            self.progress.update(
                self.task_overall,
                completed=min(tot_done, tot_plan),
                total=tot_plan,
                info=f"{int(tot_done):,}/{int(tot_plan):,} tok",
            )
        else:
            self.progress.update(self.task_overall, completed=0, total=100, info="N/A")

        # Header Panel
        hdr_tbl = Table.grid(expand=True)
        hdr_tbl.add_column(ratio=2)
        hdr_tbl.add_column(ratio=1, justify="right")
        hdr_tbl.add_row(
            f"[bold cyan]PhytoSim AI · AKM v2 Training Monitor[/]  [dim]({self.work_dir})[/]",
            f"[{status_color}]● {status}[/]  [dim]PID {state.get('pid', 'N/A')}[/]",
        )
        hdr_tbl.add_row(
            f"[white]Model:[/] [cyan]{state.get('model_name', 'PaperEncoderDecoderAKM 6+6 RoPE')}[/] "
            f"([bold]{_fmt_num(state.get('param_count'))}[/] params)  |  "
            f"[white]Corpus:[/] [cyan]{state.get('corpus_name', 'text_v3')}[/]",
            f"[white]Updated:[/] [dim]{state.get('updated_at', 'N/A')}[/]",
        )

        # Progress Details Table
        prog_tbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        prog_tbl.add_column("k1", style="dim", ratio=1)
        prog_tbl.add_column("v1", style="bold white", ratio=1)
        prog_tbl.add_column("k2", style="dim", ratio=1)
        prog_tbl.add_column("v2", style="bold white", ratio=1)

        ep_cur = state.get("epoch")
        ep_max = state.get("max_epochs")
        step_cur = state.get("global_step")
        step_tot = state.get("total_planned_steps")
        cov_pct = state.get("unique_corpus_coverage_pct")
        elapsed_s = state.get("elapsed_seconds")
        rem_s = state.get("remaining_seconds")

        prog_tbl.add_row(
            "Epoch",
            f"{(int(ep_cur) + 1) if ep_cur is not None else 'N/A'} / {ep_max if ep_max is not None else 'N/A'}",
            "Optimizer Step",
            f"{_fmt_num(step_cur)} / {_fmt_num(step_tot)}",
        )
        prog_tbl.add_row(
            "Current Shard",
            f"[cyan]{state.get('current_shard', 'N/A')}[/]",
            "Unique Coverage",
            f"{_fmt_num(cov_pct, '.2f')}%" if cov_pct is not None else "N/A",
        )
        prog_tbl.add_row(
            "Inst / Avg Speed",
            f"[green]{_fmt_num(state.get('inst_tok_s'), ',.1f')}[/] / [cyan]{_fmt_num(state.get('avg_tok_s'), ',.1f')}[/] tok/s",
            "Elapsed / Remaining",
            f"{_fmt_duration(elapsed_s)} / [yellow]{_fmt_duration(rem_s)}[/]",
        )
        prog_tbl.add_row(
            "Processed / Planned",
            f"{_fmt_num(state.get('total_tokens_done'))} / {_fmt_num(state.get('total_tokens_planned'))}",
            "Est. Completion",
            f"[cyan]{_fmt_eta_date(rem_s)}[/]",
        )

        prog_group = Table.grid(expand=True)
        prog_group.add_row(self.progress)
        prog_group.add_row(prog_tbl)

        # Model Metrics Table
        m_tbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        m_tbl.add_column("k", style="dim", width=22)
        m_tbl.add_column("v", style="bold white")
        m_tbl.add_row("Train Loss / MA", f"{_fmt_num(state.get('train_loss'), '.4f')} / [cyan]{_fmt_num(state.get('ma_loss'), '.4f')}[/]")
        m_tbl.add_row("Val Loss / Best Val", f"{_fmt_num(state.get('val_loss'), '.4f')} / [green]{_fmt_num(state.get('best_val_loss'), '.4f')}[/]")
        m_tbl.add_row("Train PPL / Val PPL", f"{_fmt_num(state.get('train_ppl'), '.2f')} / [cyan]{_fmt_num(state.get('val_ppl'), '.2f')}[/]")
        m_tbl.add_row("LR / Grad Norm", f"{_fmt_num(state.get('lr'), '.2e')} / {_fmt_num(state.get('grad_norm'), '.3f')}")
        m_tbl.add_row(
            "Budget / Accum / Pat",
            f"{state.get('token_budget', 'N/A')} / {state.get('accumulation', 'N/A')} / "
            f"{state.get('patience_used', 0)}/{state.get('max_patience', 'N/A')}",
        )
        m_tbl.add_row("Loss History", f"[yellow]{_sparkline(loss_history, width=24)}[/]")

        # Hardware Telemetry Table
        hw_tbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        hw_tbl.add_column("k", style="dim", width=14)
        hw_tbl.add_column("v")
        vram_u, vram_t = hw.get("vram_used_mib"), hw.get("vram_total_mib")
        vram_pct = (100.0 * vram_u / vram_t) if (vram_u is not None and vram_t) else None
        ram_u, ram_t = hw.get("ram_used_gib"), hw.get("ram_total_gib")
        ram_pct = (100.0 * ram_u / ram_t) if (ram_u is not None and ram_t) else None

        hw_tbl.add_row("GPU Util", _mini_bar(hw.get("gpu_util_pct"), width=12))
        vram_txt = Text()
        vram_txt.append_text(_mini_bar(vram_pct, width=10))
        if vram_u is not None and vram_t is not None:
            vram_txt.append(f" ({vram_u:.0f}/{vram_t:.0f} MiB)", style="dim")
        hw_tbl.add_row("GPU VRAM", vram_txt)
        temp = hw.get("gpu_temp_c")
        temp_style = "red" if (temp and temp >= 88) else ("yellow" if (temp and temp >= 80) else "green")
        hw_tbl.add_row(
            "Temp / Power",
            Text.assemble(
                (f"{temp:.0f}°C" if temp is not None else "N/A", temp_style),
                (" / ", "dim"),
                (f"{hw['gpu_power_w']:.1f} W" if hw.get("gpu_power_w") is not None else "N/A", "cyan"),
            ),
        )
        hw_tbl.add_row("CPU Util", _mini_bar(hw.get("cpu_pct"), width=12))
        ram_txt = Text()
        ram_txt.append_text(_mini_bar(ram_pct, width=10))
        if ram_u is not None and ram_t is not None:
            ram_txt.append(f" ({ram_u:.1f}/{ram_t:.1f} GiB)", style="dim")
        hw_tbl.add_row("System RAM", ram_txt)
        hw_tbl.add_row("Disk Free", f"[green]{_fmt_num(hw.get('disk_free_gib'), '.2f')} GiB[/]" if hw.get("disk_free_gib") is not None else "N/A")

        # Checkpoints Table
        c_tbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        c_tbl.add_column("k", style="dim", width=18)
        c_tbl.add_column("v", style="white")
        c_tbl.add_row("Latest Ckpt", f"[cyan]{state.get('latest_ckpt', 'N/A')}[/] ({_fmt_num(state.get('latest_ckpt_mib'), '.1f')} MiB)")
        c_tbl.add_row("Best Ckpt", f"[green]{state.get('best_ckpt', 'N/A')}[/] ({_fmt_num(state.get('best_ckpt_mib'), '.1f')} MiB)")
        c_tbl.add_row("Last Saved", str(state.get("last_save_time", "N/A")))
        c_tbl.add_row("Resume Status", str(state.get("resume_status", "N/A")))
        c_tbl.add_row("Next Ckpt", str(state.get("next_ckpt", "N/A")))

        # Events Log + Latest Eval Generated Output + Checkpoint Comparisons & Active Warnings
        ev_text = Text("\n".join(events[-6:]) if events else "No training events recorded yet.", style="white")
        latest_eval = state.get("_latest_eval") or {}
        warnings_list: list[str] = []
        if float(state.get("skipped_updates") or 0) > 0:
            warnings_list.append(f"Skipped updates: {state.get('skipped_updates')}")
        if float(state.get("grad_norm") or 0) > 25.0:
            warnings_list.append(f"High grad norm: {_fmt_num(state.get('grad_norm'), '.2f')}")
        if latest_eval:
            if float(latest_eval.get("repeat_3gram") or 0) > 0.10:
                warnings_list.append(f"Elevated 3-gram repeat: {latest_eval.get('repeat_3gram')}")
            eval_txt = Text()
            eval_txt.append(
                f"Step {latest_eval.get('step', 'N/A')} | val={_fmt_num(latest_eval.get('val_loss'), '.4f')} | "
                f"fact={_fmt_num(latest_eval.get('agri_fact_recall'), '.3f')} | "
                f"rep3={_fmt_num(latest_eval.get('repeat_3gram'), '.3f')} | "
                f"id={_fmt_num(latest_eval.get('identity_acc', latest_eval.get('identity_hit')), '.2f')} | "
                f"score={_fmt_num(latest_eval.get('quality_score'), '.3f')}\n",
                style="cyan",
            )
            eval_txt.append(f"Prompt: {str(latest_eval.get('prompt', ''))[:85]}\n", style="dim")
            eval_txt.append(f"Reply: {str(latest_eval.get('greedy', '')).replace(chr(10), ' ')[:155]}\n", style="white")
            eval_txt.append(
                f"Warnings: {', '.join(warnings_list) if warnings_list else 'None (healthy)'}",
                style="red" if warnings_list else "green",
            )
        else:
            eval_txt = Text("No evaluation generation outputs recorded yet.", style="dim")

        # Assemble Responsive Layout
        layout = Layout()
        layout.split_column(
            Layout(Panel(hdr_tbl, border_style="cyan"), size=5),
            Layout(Panel(prog_group, title="[bold cyan]Live Training Progress", border_style="cyan"), size=11),
            Layout(name="middle", ratio=1),
            Layout(name="bottom", size=10),
        )
        layout["middle"].split_row(
            Layout(Panel(m_tbl, title="[bold yellow]Live Model Metrics", border_style="yellow")),
            Layout(Panel(hw_tbl, title="[bold green]Hardware Telemetry", border_style="green")),
        )
        layout["bottom"].split_row(
            Layout(Panel(c_tbl, title="[bold magenta]Checkpoints", border_style="magenta"), ratio=1),
            Layout(Panel(ev_text, title="[bold white]Rolling Training Events", border_style="white"), ratio=1),
            Layout(Panel(eval_txt, title="[bold cyan]Latest Eval & Generated Output", border_style="cyan"), ratio=1),
        )
        return layout


def write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            time.sleep(0.03 * (attempt + 1))


def read_telemetry_state(work_dir: Path) -> tuple[dict[str, Any], list[str], list[float]]:
    state_path = work_dir / "telemetry_state.json"
    state: dict[str, Any] = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    events: list[str] = []
    ev_path = work_dir / "events.jsonl"
    if ev_path.exists():
        try:
            lines = ev_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-10:]
            for ln in lines:
                if ln.strip():
                    obj = json.loads(ln)
                    events.append(f"[{obj.get('time', '--:--:--')}] {obj.get('msg', '')}")
        except Exception:
            pass

    loss_hist: list[float] = []
    step_path = work_dir / "metrics_steps.jsonl"
    if step_path.exists():
        try:
            lines = step_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]
            for ln in lines:
                if ln.strip():
                    obj = json.loads(ln)
                    if obj.get("train_loss") is not None:
                        loss_hist.append(float(obj["train_loss"]))
        except Exception:
            pass

    eval_path = work_dir / "metrics_evals.jsonl"
    if eval_path.exists():
        try:
            elines = [ln for ln in eval_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if elines:
                state["_latest_eval"] = json.loads(elines[-1])
        except Exception:
            pass

    # Check if tracked PID died unexpectedly
    pid = state.get("pid")
    if state.get("status") == "RUNNING" and pid and not psutil.pid_exists(int(pid)):
        state["status"] = "IDLE"
    return state, events, loss_hist


def run_readonly_monitor(work_dir: Path, refresh_hz: float = 1.0) -> None:
    """Standalone read-only dashboard polling telemetry_state.json without touching GPU training."""
    console = Console()
    hw = HardwareMonitor(work_dir=work_dir, interval=1.5)
    hw.start()
    renderer = AKMDashboardRenderer(work_dir=work_dir)
    try:
        with Live(console=console, refresh_per_second=refresh_hz, screen=True) as live:
            while True:
                state, events, loss_hist = read_telemetry_state(work_dir)
                if not state:
                    state = {
                        "status": "IDLE",
                        "model_name": "PaperEncoderDecoderAKM 6+6 RoPE",
                        "corpus_name": "text_v3",
                    }
                live.update(renderer.build_renderable(state, hw.snapshot(), events, loss_hist))
                time.sleep(1.2)
    except KeyboardInterrupt:
        pass
    finally:
        hw.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Read-only Rich live monitor for AKM v2")
    p.add_argument("--work", type=Path, default=Path("runs/akm-paper-v2"))
    args = p.parse_args()
    run_readonly_monitor(args.work)


if __name__ == "__main__":
    main()
