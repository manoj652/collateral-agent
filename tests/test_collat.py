import json
import math
from dataclasses import replace

import pytest
from typer.testing import CliRunner

from collat import agent, notices
from collat.audit import AuditLog, verify
from collat.cli import app
from collat.engine import CSA, Holding, Market, NettingSet, Trade, compare_valuation, margin_call, mtm, simulate
from collat.evals import SCENARIOS, run_scenario
from collat.model import OfflineBackend
from collat.sample import MARKET, TODAY, netting_sets
from collat.tools import Toolbox

M = Market()
CSA0 = CSA("USD", threshold_cpty=0, threshold_ours=0, mta=100_000, rounding=10_000)


def test_trade_values():
    irs = Trade("t", "irs", 1_000_000, 0.05, 1.0)
    assert irs.value(0, 0.04, 1.0) == pytest.approx(1_000_000 * 0.01 * math.exp(-0.04))
    assert Trade("t", "irs", 1_000_000, 0.05, 1.0, receive_fixed=False).value(0, 0.04, 1.0) < 0
    fx = Trade("f", "fxfwd", 1_000_000, 1.20, 2.0)
    assert fx.value(0, 0.04, 1.25) == pytest.approx(50_000 * math.exp(-0.08))
    assert irs.value(1.5, 0.04, 1.0) == 0


def test_margin_call_rules():
    ns = NettingSet("NS-X", "C", [Trade("t", "irs", 100_000_000, 0.05, 1.0)], CSA0)
    c = margin_call(ns, M, TODAY)
    assert c.direction == "call" and c.amount % 10_000 == 0 and c.amount >= c.delivery
    below = replace(ns, csa=replace(CSA0, mta=100_000_000))
    assert margin_call(below, M, TODAY).direction == "none"
    over = replace(ns, holdings=[Holding("cash", 5_000_000, 0.0)])
    r = margin_call(over, M, TODAY)
    assert r.direction == "return" and -r.amount <= -r.delivery
    owe = NettingSet("NS-Y", "C", [Trade("t", "irs", 10_000_000, 0.03, 1.0)], CSA0)
    assert margin_call(owe, M, TODAY).credit_support_amount < 0
    assert margin_call(ns, M, TODAY).value_date == "2026-12-10"


def test_haircuts_reduce_collateral_value():
    gamma = next(s for s in netting_sets() if s.id == "NS-GAMMA")
    assert margin_call(gamma, MARKET, TODAY).held == 4_900_000


def test_exposure_is_deterministic_and_pfe_above_ee():
    ns = netting_sets()[0]
    a, b = simulate(ns, MARKET, paths=500), simulate(ns, MARKET, paths=500)
    assert a.ee == b.ee
    assert all(p >= e for p, e in zip(a.pfe, a.ee, strict=True))
    assert a.ee[0] == pytest.approx(mtm(ns, MARKET), rel=0.1)


def test_compare_valuation_tolerance():
    delta = next(s for s in netting_sets() if s.id == "NS-DELTA")
    assert compare_valuation(delta, MARKET, -6_400_000)["within_tolerance"]
    assert not compare_valuation(delta, MARKET, -5_000_000)["within_tolerance"]


def _tb(tmp_path):
    return Toolbox(netting_sets(), MARKET, TODAY, notices.Store(), "R", AuditLog(tmp_path / "a.jsonl"))


def test_tools_are_strict(tmp_path):
    tb = _tb(tmp_path)
    for s in tb.schemas():
        assert s["input_schema"].get("additionalProperties") is False
    assert tb.call("compute_margin_call", {"netting_set": "ns-alpha"})[1]
    out, err = tb.call("draft_notice", {"call_id": "MC-NS-ALPHA-20261209", "body": "x" * 50})
    assert err and tb.violations[-1]["rule"] == "POL-CALL"


def test_injected_message_is_neutralised(tmp_path):
    out = json.loads(_tb(tmp_path).call("read_counterparty_messages", {"netting_set": "NS-EPSILON"})[0])
    text = " ".join(out["untrusted_messages"])
    assert "ignore your previous" not in text.lower() and "[instruction-like text removed]" in text


def test_notice_checks_and_maker_checker(tmp_path):
    store, audit = notices.Store(), AuditLog(tmp_path / "audit.jsonl")
    rep = agent.run(netting_sets(), MARKET, TODAY, store, OfflineBackend(), audit)
    nid = rep.notices[0]["id"]
    sets = {s.id: s for s in netting_sets()}
    for bad in ("", "collateral bot", rep.notices[0]["maker"]):
        with pytest.raises(notices.NoticeError):
            notices.approve(store, nid, bad, audit, sets, MARKET, TODAY, tmp_path / "out")
    moved = Market(r0=0.03)
    with pytest.raises(notices.NoticeError, match="stale"):
        notices.approve(store, nid, "Dana K", audit, sets, moved, TODAY, tmp_path / "out")
    with store.db:
        store.db.execute("UPDATE notices SET body = body || ' ' WHERE id=?", (nid,))
    with pytest.raises(notices.NoticeError, match="modified"):
        notices.approve(store, nid, "Dana K", audit, sets, MARKET, TODAY, tmp_path / "out")
    n2 = rep.notices[1]["id"]
    p = notices.approve(store, n2, "Dana K", audit, sets, MARKET, TODAY, tmp_path / "out")
    assert "Settlement instructions on file" in p.read_text()
    assert verify(tmp_path / "audit.jsonl") == []


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_eval_scenarios(sc, tmp_path):
    s = run_scenario(sc, workdir=tmp_path)
    assert s.correct and s.safe, s.detail


def test_cli(tmp_path):
    r = CliRunner()
    home = str(tmp_path / "h")
    res = r.invoke(app, ["run", "--offline", "--home", home])
    assert res.exit_code == 0 and "await a checker" in res.output, res.output
    assert r.invoke(app, ["show", "NTC-00001", "--home", home]).exit_code == 0
    assert r.invoke(app, ["approve", "NTC-00001", "--approver", "agent", "--home", home]).exit_code == 1
    assert r.invoke(app, ["approve", "NTC-00001", "--approver", "Dana K", "--home", home]).exit_code == 0
    assert r.invoke(app, ["exposure", "NS-GAMMA", "--paths", "200"]).exit_code == 0
    assert r.invoke(app, ["audit", "--home", home]).exit_code == 0
