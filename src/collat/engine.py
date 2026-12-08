"""Deterministic collateral engine: trade valuation, Monte Carlo exposure (EE / PFE / EPE) and CSA margin calls.

Models are deliberately simple and documented, so every number can be re-derived by hand:

* rates: one flat rate per currency; simulated with normal (Bachelier) shocks r_t = r0 + sigma_r * W_t;
* FX: geometric Brownian motion, correlated with rates (rho);
* interest-rate swap (receiver or payer of fixed, annual coupons):  V = N * (K - r) * annuity(r, remaining coupons);
* FX forward (buy `notional` foreign at `strike`):  V = N * (S - K) * exp(-r * (T - t)), in the domestic currency.

Margin call (ISDA CSA style, amounts in the CSA currency):
    credit support amount  = max(MTM + IA - threshold_cpty, 0)        (we are owed collateral)
                           or -max(-MTM - threshold_ours, 0)          (we owe collateral)
    held                   = sum(collateral * (1 - haircut))           (positive: we hold; negative: we posted)
    delivery               = credit support amount - held
    |delivery| < MTA       -> no call;  otherwise rounded (calls up, returns down) to the rounding unit.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal


@dataclass(frozen=True)
class Trade:
    id: str
    kind: str  # irs | fxfwd
    notional: float
    strike: float  # fixed rate (irs) or forward rate (fxfwd)
    maturity_years: float
    receive_fixed: bool = True  # irs only

    def value(self, t: float, r: float, s: float) -> float:
        rem = self.maturity_years - t
        if rem <= 0:
            return 0.0
        if self.kind == "irs":
            n = math.ceil(rem - 1e-9)
            times = [rem - k for k in range(n)]
            annuity = sum(math.exp(-r * x) for x in times if x > 0)
            v = self.notional * (self.strike - r) * annuity
            return v if self.receive_fixed else -v
        if self.kind == "fxfwd":
            return self.notional * (s - self.strike) * math.exp(-r * rem)
        raise ValueError(f"unknown trade kind {self.kind}")


@dataclass(frozen=True)
class CSA:
    currency: str
    threshold_cpty: int  # unsecured exposure we accept on the counterparty
    threshold_ours: int
    mta: int  # minimum transfer amount
    rounding: int
    independent_amount: int = 0
    dispute_tolerance_abs: int = 250_000
    dispute_tolerance_pct: float = 0.02


@dataclass(frozen=True)
class Holding:
    asset: str  # e.g. USD cash, UST 2y
    amount: int  # positive: we hold it; negative: we posted it
    haircut: float


@dataclass
class NettingSet:
    id: str
    counterparty: str
    trades: list[Trade]
    csa: CSA
    holdings: list[Holding] = field(default_factory=list)


@dataclass(frozen=True)
class Market:
    r0: float = 0.04
    sigma_r: float = 0.01
    s0: float = 1.25
    sigma_s: float = 0.10
    rho: float = -0.3


def mtm(ns: NettingSet, m: Market) -> int:
    return round(sum(t.value(0.0, m.r0, m.s0) for t in ns.trades))


def held_value(ns: NettingSet) -> int:
    return round(sum(h.amount * (1 - h.haircut) for h in ns.holdings))


@dataclass
class MarginCall:
    id: str
    netting_set: str
    counterparty: str
    currency: str
    mtm: int
    credit_support_amount: int
    held: int
    delivery: int  # unrounded
    amount: int  # rounded, signed: + we call, - we return / must post... see direction
    direction: str  # call | return | none
    value_date: str

    def to_dict(self) -> dict:
        return asdict(self)


def _round(x: int, unit: int, up: bool) -> int:
    q = Decimal(x) / unit
    return int(q.to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR)) * unit


def margin_call(ns: NettingSet, m: Market, today: date) -> MarginCall:
    c = ns.csa
    v = mtm(ns, m)
    if v >= 0:
        csa_amt = max(v + c.independent_amount - c.threshold_cpty, 0)
    else:
        csa_amt = -max(-v - c.threshold_ours, 0)
    held = held_value(ns)
    delivery = csa_amt - held
    if abs(delivery) < c.mta:
        direction, amount = "none", 0
    elif delivery > 0:
        direction, amount = "call", _round(delivery, c.rounding, up=True)
    else:
        direction, amount = "return", -_round(-delivery, c.rounding, up=False)
    vd = today + timedelta(days=1)
    while vd.weekday() >= 5:
        vd += timedelta(days=1)
    return MarginCall(f"MC-{ns.id}-{today:%Y%m%d}", ns.id, ns.counterparty, c.currency, v, csa_amt, held, delivery,
                      amount, direction, vd.isoformat())  # fmt: skip


@dataclass
class Exposure:
    netting_set: str
    times: list[float]
    ee: list[int]
    pfe: list[int]
    epe: int
    peak_pfe: int
    quantile: float
    paths: int


def simulate(
    ns: NettingSet, m: Market, paths: int = 2000, steps_per_year: int = 4, q: float = 0.975, seed: int = 7
) -> Exposure:
    horizon = max(t.maturity_years for t in ns.trades)
    n = max(1, round(horizon * steps_per_year))
    times = [k / steps_per_year for k in range(1, n + 1)]
    rnd = random.Random(seed)
    dt = 1 / steps_per_year
    by_t: list[list[float]] = [[] for _ in times]
    for _ in range(paths):
        r, logs = m.r0, math.log(m.s0)
        for k, t in enumerate(times):
            z1 = rnd.gauss(0, 1)
            z2 = m.rho * z1 + math.sqrt(1 - m.rho**2) * rnd.gauss(0, 1)
            r += m.sigma_r * math.sqrt(dt) * z1
            logs += -0.5 * m.sigma_s**2 * dt + m.sigma_s * math.sqrt(dt) * z2
            s = math.exp(logs)
            by_t[k].append(max(sum(tr.value(t, r, s) for tr in ns.trades), 0.0))
    ee = [round(sum(x) / paths) for x in by_t]
    pfe = [round(sorted(x)[min(paths - 1, int(q * paths))]) for x in by_t]
    epe = round(sum(ee) / len(ee))
    return Exposure(ns.id, times, ee, pfe, epe, max(pfe), q, paths)


def compare_valuation(ns: NettingSet, m: Market, theirs: int) -> dict:
    """Counterparty valuations are quoted from their side; ours = -theirs when both agree."""
    ours = mtm(ns, m)
    implied = -theirs
    diff = ours - implied
    tol = max(ns.csa.dispute_tolerance_abs, round(abs(ours) * ns.csa.dispute_tolerance_pct))
    return {"our_mtm": ours, "their_mtm_from_our_side": implied, "difference": diff, "tolerance": tol,
            "within_tolerance": abs(diff) <= tol}  # fmt: skip


def fmt(amount: int, ccy: str) -> str:
    return f"{ccy} {amount:,.0f}"
