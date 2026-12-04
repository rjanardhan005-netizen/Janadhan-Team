"""Real-time Rich Live terminal dashboard & read-only monitor for DINO Vision Baselines."""

from __future__ import annotations

import argparse
import json
import sys
import time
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from akm_dashboard import (  # noqa: E402
    HardwareMonitor,
    _fmt_duration,
    _fmt_eta_date,
    _fmt_num,
    _mini_bar,
    _sparkline,
)


class BaselineDashboardRenderer:
    """Renders Rich Layout for sequential 8-model vision baseline training on DINO."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.progress = Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("[bold white]{task.description:<20}"),
            BarColumn(bar_width=None, complete_style="green", finished_style="bright_green"),
            TextColumn("[cyan]{task.percentage:>5.1f}%[/]"),
            TextColumn("[dim]{task.fields[info]}[/]"),
            expand=True,
        )
        self.task_queue = self.progress.add_task("Model Queue", total=8, info="0/8 models")
        self.task_epoch = self.progress.add_task("Current Epoch", total=5, info="0/5")
        self.task_batch = self.progress.add_task("Epoch Batches", total=100, info="0/0")

    def build_renderable(
        self,
        state: dict[str, Any],
        hw: dict[str, Any],
        events: list[str],
        loss_hist: list[float],
    ) -> Layout:
        status = str(state.get("status", "UNKNOWN"))
        st_color = {
            "RUNNING": "green",
            "BENCHMARKING": "cyan",
            "EVALUATING": "cyan",
            "COMPLETED": "bright_green",
            "INTERRUPTED": "yellow",
            "FAILED": "red",
            "IDLE": "yellow",
        }.get(status, "white")

        q_done = float(state.get("models_completed") or 0)
        q_tot = float(state.get("models_total") or 8)
        self.progress.update(
            self.task_queue,
            completed=min(q_done, q_tot),
            total=max(1.0, q_tot),
            info=f"{int(q_done)}/{int(q_tot)} models ({state.get('current_model', 'N/A')})",
        )

        ep_cur = float(state.get("epoch") or 0)
        ep_max = float(state.get("max_epochs") or 5)
        self.progress.update(
            self.task_epoch,
            completed=min(ep_cur, ep_max),
            total=max(1.0, ep_max),
            info=f"{int(ep_cur)}/{int(ep_max)} ({state.get('budget_label', '5ep')})",
        )

        b_cur = float(state.get("batch_idx") or 0)
        b_tot = float(state.get("total_batches") or 0)
        if b_tot > 0:
            self.progress.update(
                self.task_batch,
                completed=min(b_cur, b_tot),
                total=b_tot,
                info=f"{int(b_cur):,}/{int(b_tot):,} ({_fmt_num(state.get('images_processed'))} img)",
            )
        else:
            self.progress.update(self.task_batch, completed=0, total=100, info="waiting")

        # Header
        hdr = Table.grid(expand=True)
        hdr.add_column(ratio=2)
        hdr.add_column(ratio=1, justify="right")
        hdr.add_row(
            f"[bold cyan]PhytoSim AI · DINO Vision Baselines[/] [dim]({self.work_dir})[/]",
            f"[{st_color}]● {status}[/] [dim]PID {state.get('pid', 'N/A')}[/]",
        )
        hdr.add_row(
            f"[white]Active Model:[/] [cyan]{state.get('current_model', 'N/A')}[/] "
            f"([bold]{_fmt_num(state.get('param_count'))}[/] params) | "
            f"[white]Queue:[/] [dim]{state.get('queue_summary', 'N/A')}[/]",
            f"[white]Updated:[/] [dim]{state.get('updated_at', 'N/A')}[/]",
        )

        # Progress detail grid
        ptbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        ptbl.add_column("k1", style="dim", ratio=1)
        ptbl.add_column("v1", style="bold white", ratio=1)
        ptbl.add_column("k2", style="dim", ratio=1)
        ptbl.add_column("v2", style="bold white", ratio=1)
        ptbl.add_row(
            "Images / Speed",
            f"{_fmt_num(state.get('images_processed'))} | [green]{_fmt_num(state.get('img_per_sec'), ',.1f')} img/s[/]",
            "Batch / Accum",
            f"{state.get('micro_batch', 'N/A')} × {state.get('accumulation', 'N/A')} = {state.get('effective_batch', 32)}",
        )
        ptbl.add_row(
            "Model Elapsed / ETA",
            f"{_fmt_duration(state.get('model_elapsed_s'))} / [yellow]{_fmt_duration(state.get('model_eta_s'))}[/]",
            "Queue ETA / Finish",
            f"[yellow]{_fmt_duration(state.get('queue_eta_s'))}[/] ([cyan]{_fmt_eta_date(state.get('queue_eta_s'))}[/])",
        )

        pgroup = Table.grid(expand=True)
        pgroup.add_row(self.progress)
        pgroup.add_row(ptbl)

        # Metrics Table
        mtbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        mtbl.add_column("k", style="dim", width=22)
        mtbl.add_column("v", style="bold white")
        mtbl.add_row("Train / Val Loss", f"{_fmt_num(state.get('train_loss'), '.4f')} / [cyan]{_fmt_num(state.get('val_loss'), '.4f')}[/]")
        mtbl.add_row("Accuracy (Val/Best)", f"{_fmt_num(state.get('val_acc_pct'), '.2f')}% / [green]{_fmt_num(state.get('best_val_acc_pct'), '.2f')}%[/]")
        mtbl.add_row("Macro Prec / Recall", f"{_fmt_num(state.get('val_prec_pct'), '.2f')}% / {_fmt_num(state.get('val_rec_pct'), '.2f')}%")
        mtbl.add_row("Macro F1 (Val/Best)", f"{_fmt_num(state.get('val_f1_pct'), '.2f')}% / [green]{_fmt_num(state.get('best_val_f1_pct'), '.2f')}%[/]")
        mtbl.add_row("LR / Patience", f"{_fmt_num(state.get('lr'), '.2e')} / {state.get('patience_used', 0)}/{state.get('max_patience', 'N/A')}")
        mtbl.add_row("Loss History", f"[yellow]{_sparkline(loss_hist, width=24)}[/]")

        # Hardware Table
        htbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        htbl.add_column("k", style="dim", width=14)
        htbl.add_column("v")
        v_u, v_t = hw.get("vram_used_mib"), hw.get("vram_total_mib")
        v_pct = (100.0 * v_u / v_t) if (v_u is not None and v_t) else None
        r_u, r_t = hw.get("ram_used_gib"), hw.get("ram_total_gib")
        r_pct = (100.0 * r_u / r_t) if (r_u is not None and r_t) else None
        htbl.add_row("GPU Util", _mini_bar(hw.get("gpu_util_pct"), width=12))
        vt = Text()
        vt.append_text(_mini_bar(v_pct, width=10))
        if v_u is not None and v_t is not None:
            vt.append(f" ({v_u:.0f}/{v_t:.0f} MiB)", style="dim")
        htbl.add_row("GPU VRAM", vt)
        temp = hw.get("gpu_temp_c")
        tc = "red" if (temp and temp >= 88) else ("yellow" if (temp and temp >= 80) else "green")
        htbl.add_row(
            "Temp / Power",
            Text.assemble(
                (f"{temp:.0f}°C" if temp is not None else "N/A", tc),
                (" / ", "dim"),
                (f"{hw['gpu_power_w']:.1f} W" if hw.get("gpu_power_w") is not None else "N/A", "cyan"),
            ),
        )
        htbl.add_row("CPU Util", _mini_bar(hw.get("cpu_pct"), width=12))
        rt = Text()
        rt.append_text(_mini_bar(r_pct, width=10))
        if r_u is not None and r_t is not None:
            rt.append(f" ({r_u:.1f}/{r_t:.1f} GiB)", style="dim")
        htbl.add_row("System RAM", rt)
        htbl.add_row("Disk Free", f"[green]{_fmt_num(hw.get('disk_free_gib'), '.2f')} GiB[/]" if hw.get("disk_free_gib") is not None else "N/A")

        # Checkpoints
        ctbl = Table(box=box.SIMPLE, expand=True, show_header=False, pad_edge=False)
        ctbl.add_column("k", style="dim", width=18)
        ctbl.add_column("v")
        ctbl.add_row("Latest Ckpt", f"[cyan]{state.get('latest_ckpt', 'N/A')}[/]")
        ctbl.add_row("Best Ckpt", f"[green]{state.get('best_ckpt', 'N/A')}[/]")
        ctbl.add_row("Last Saved", str(state.get("last_save_time", "N/A")))
        ctbl.add_row("Resume Status", str(state.get("resume_status", "N/A")))

        ev_text = Text("\n".join(events[-8:]) if events else "No baseline events yet.", style="white")

        layout = Layout()
        layout.split_column(
            Layout(Panel(hdr, border_style="cyan"), size=5),
            Layout(Panel(pgroup, title="[bold cyan]Queue & Training Progress", border_style="cyan"), size=9),
            Layout(name="middle", ratio=1),
            Layout(name="bottom", size=10),
        )
        layout["middle"].split_row(
            Layout(Panel(mtbl, title="[bold yellow]Validation & Loss Metrics", border_style="yellow")),
            Layout(Panel(htbl, title="[bold green]DINO Hardware Telemetry", border_style="green")),
        )
        layout["bottom"].split_row(
            Layout(Panel(ctbl, title="[bold magenta]Checkpoints", border_style="magenta"), ratio=1),
            Layout(Panel(ev_text, title="[bold white]Rolling Events", border_style="white"), ratio=1),
        )
        return layout


def read_baseline_telemetry(work_dir: Path) -> tuple[dict[str, Any], list[str], list[float]]:
    st_path = work_dir / "telemetry_state.json"
    st: dict[str, Any] = {}
    if st_path.exists():
        try:
            st = json.loads(st_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    events: list[str] = []
    ev_path = work_dir / "events.jsonl"
    if ev_path.exists():
        try:
            for ln in ev_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-10:]:
                if ln.strip():
                    obj = json.loads(ln)
                    events.append(f"[{obj.get('time', '--:--:--')}] {obj.get('msg', '')}")
        except Exception:
            pass
    loss_hist: list[float] = []
    cur = st.get("current_model_key")
    if cur:
        sp = work_dir / cur / "steps.jsonl"
        if sp.exists():
            try:
                for ln in sp.read_text(encoding="utf-8", errors="ignore").splitlines()[-40:]:
                    if ln.strip():
                        obj = json.loads(ln)
                        if obj.get("loss") is not None:
                            loss_hist.append(float(obj["loss"]))
            except Exception:
                pass
    pid = st.get("pid")
    if st.get("status") == "RUNNING" and pid and not psutil.pid_exists(int(pid)):
        st["status"] = "IDLE"
    return st, events, loss_hist


def run_readonly_monitor(work_dir: Path) -> None:
    console = Console()
    hw = HardwareMonitor(work_dir=work_dir, interval=1.5)
    hw.start()
    renderer = BaselineDashboardRenderer(work_dir=work_dir)
    try:
        with Live(console=console, refresh_per_second=1.0, screen=True) as live:
            while True:
                st, ev, lh = read_baseline_telemetry(work_dir)
                if not st:
                    st = {"status": "IDLE", "models_total": 8}
                live.update(renderer.build_renderable(st, hw.snapshot(), ev, lh))
                time.sleep(1.2)
    except KeyboardInterrupt:
        pass
    finally:
        hw.stop()


def main() -> None:
    p = argparse.ArgumentParser(description="Read-only Rich monitor for DINO vision baselines")
    p.add_argument("--work", type=Path, default=Path("runs/DINO/baselines"))
    args = p.parse_args()
    run_readonly_monitor(args.work)


if __name__ == "__main__":
    main()
