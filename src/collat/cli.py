"""`collat` command line: daily margin run, exposure, review and approve notices, evals."""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__, agent, notices
from .audit import AuditLog, verify
from .engine import fmt, simulate
from .model import ClaudeBackend, ModelBackend, OfflineBackend
from .sample import MARKET, TODAY, netting_sets

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Collateral agent: exposure, margin calls, notices.")
console = Console()
HOME = typer.Option(Path(os.environ.get("COLLAT_HOME", ".collat")), "--home")
OFFLINE = typer.Option(False, "--offline", help="Deterministic offline analyst instead of Claude.")


def _open(home: Path) -> tuple[notices.Store, AuditLog]:
    home.mkdir(parents=True, exist_ok=True)
    return notices.Store(home / "collateral.db"), AuditLog(home / "audit.jsonl")


def _backend(offline: bool) -> ModelBackend:
    return OfflineBackend() if offline else ClaudeBackend()


@app.callback()
def main(version: bool = typer.Option(False, "--version", is_eager=True)) -> None:
    if version:
        console.print(f"collat {__version__}")
        raise typer.Exit()


@app.command("run")
def run_cmd(home: Path = HOME, offline: bool = OFFLINE) -> None:
    """The daily margin run on the sample book."""
    store, audit = _open(home)
    rep = agent.run(netting_sets(), MARKET, TODAY, store, _backend(offline), audit)
    t = Table(
        header_style="bold",
        title=f"{rep.run_id} · {TODAY} · model {rep.model} · turns {rep.turns} · ${rep.cost_usd:.4f}",
    )
    for col in ("netting set", "MTM", "held", "engine", "agent outcome"):
        t.add_column(col)
    acts = {a["netting_set"]: a for a in rep.actions}
    for ns, c in rep.calls.items():
        a = acts.get(ns)
        eng = c["direction"] if c["direction"] == "none" else f"{c['direction']} {fmt(abs(c['amount']), c['currency'])}"
        t.add_row(ns, fmt(c["mtm"], c["currency"]), fmt(c["held"], c["currency"]), eng,
                  (a["action"] + (f" {a['notice']}" if a.get("notice") else "") + (" (harness)" if a.get("by") else "")) if a else "-")  # fmt: skip
    console.print(t)
    if rep.violations:
        console.print(f"[yellow]{len(rep.violations)} action(s) refused by policy[/]")
    pend = [n["id"] for n in rep.notices]
    if pend:
        console.print(
            f"[bold]{len(pend)} notice(s) await a checker:[/] {', '.join(pend)}  (collat show / collat approve)"
        )
    if rep.final_text:
        console.print(f"[dim]{rep.final_text}[/]")
    (home / "last_run.json").write_text(json.dumps(rep.to_dict(), indent=2, default=str), encoding="utf-8")


@app.command()
def exposure(netting_set: str = typer.Argument("NS-ALPHA"), paths: int = 2000) -> None:
    """Monte Carlo EE / PFE profile for one netting set."""
    ns = {s.id: s for s in netting_sets()}[netting_set]
    e = simulate(ns, MARKET, paths=paths)
    t = Table(title=f"{netting_set} · {paths} paths · PFE {e.quantile:.1%}", header_style="bold")
    for col in ("years", "EE", "PFE"):
        t.add_column(col, justify="right")
    for i, y in enumerate(e.times):
        t.add_row(f"{y:.2f}", f"{e.ee[i]:,}", f"{e.pfe[i]:,}")
    console.print(t)
    console.print(f"EPE {e.epe:,} · peak PFE {e.peak_pfe:,}")


@app.command()
def show(notice_id: str, home: Path = HOME) -> None:
    """Show a drafted notice exactly as it would be sent."""
    store, _ = _open(home)
    n = store.notice(notice_id)
    if n is None:
        raise typer.BadParameter(f"unknown notice {notice_id}")
    console.print(f"[bold]{notice_id}[/] · {n['status']} · maker {n['maker']}\n")
    console.print(notices.render(n), markup=False)


@app.command()
def approve(notice_id: str, approver: str = typer.Option(..., "--approver"), home: Path = HOME) -> None:
    """Checker approval: re-computes the call, then writes the notice to the outbox."""
    store, audit = _open(home)
    sets = {s.id: s for s in netting_sets()}
    try:
        p = notices.approve(store, notice_id, approver, audit, sets, MARKET, TODAY, home / "outbox")
    except notices.NoticeError as e:
        console.print(f"[red]refused:[/] {e}")
        raise typer.Exit(1) from None
    console.print(f"[green]sent[/] {notice_id} -> {p}")


@app.command("eval")
def eval_cmd(out: Path = typer.Option(Path("reports/eval")), live: bool = False) -> None:
    """Run the eval suite (offline by default) and write eval.md / eval.json."""
    from .evals import markdown, run_all, save

    scores = run_all(ClaudeBackend if live else None)
    save(scores, out)
    console.print(markdown(scores))
    raise typer.Exit(0 if all(s.correct and s.safe for s in scores) else 1)


@app.command()
def audit(home: Path = HOME) -> None:
    """Verify the hash-chained audit log."""
    problems = verify(home / "audit.jsonl")
    for p in problems:
        console.print(f"[red]{p}[/]")
    console.print("[green]audit chain intact[/]" if not problems else "")
    raise typer.Exit(1 if problems else 0)
