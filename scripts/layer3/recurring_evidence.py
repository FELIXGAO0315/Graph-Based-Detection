"""Reassess old graph links against paid contracts at the review cutoff."""
from collections import defaultdict
from itertools import combinations

import pandas as pd

from case_refinement import DENSE, OVERLAP, ROUTE


RULES = ("owner_renewal", "contact_workflow", "multi_market_route")
MONTH_COLUMNS = ("any_months", "all_ages", "short_lookback", *RULES)


class PaidPaths:
    """Index distinct paid months, never invoice or approval counts."""

    def __init__(self, snap, cfg):
        v = snap.view
        end = pd.Timestamp(cfg["snapshot"])
        if v.as_of != end or cfg["labels"] is not None:
            raise ValueError("Expected a label-free view at the review cutoff")
        self.start = pd.Timestamp(cfg["window"][0]) if cfg["window"] else pd.Timestamp("1900-01-01")
        self.entity = snap.entity_of
        eng = v.tp_engagements
        eng = eng[eng.start_date.le(end) & eng.observed_at.le(end)]
        self.by_vendor = defaultdict(list)
        self.by_id = {}
        for row in eng.itertuples():
            self.by_vendor[row.record_id].append(row)
            self.by_id[row.engagement_id] = row
        p = v.tp_payments_monthly
        p = p[p.month.between(self.start, end) & p.amount_usd.gt(0)]
        cols = ["record_id", "engagement_id"]
        p = p.merge(eng[cols + ["start_date"]], on=cols, validate="many_to_one")
        p = p[p.month.ge(p.start_date.dt.to_period("M").dt.to_timestamp())]
        self.paid = p.groupby("engagement_id").month.nunique().to_dict()

    def months(self, row):
        return self.paid.get(row.engagement_id, 0)

    def owner_renewal(self, candidates, members):
        # The same beneficial owner and same sponsor must connect two distinct
        # entities before the period. Only a new contract on that path counts.
        owners = {c.evidence["person"]: set(c.evidence["paths"]) & members
                  for c in candidates if c.detector == "common_owner"
                  and c.features["declared_share"] == 0}
        for c in candidates:
            if c.detector != "ownership_overlap":
                continue
            known = owners.get(c.evidence["person"], set()) & c.members
            for sponsor, linked, formed in c.evidence["shared"].get("sponsor", []):
                if formed >= self.start:
                    continue
                contracts = [row for m in known if self.entity[m] in linked
                             for row in self.by_vendor[m] if row.sponsor_employee_id == sponsor]
                prior = {self.entity[r.record_id] for r in contracts if r.start_date < self.start}
                if len(prior) >= 2:
                    yield from (row for row in contracts if row.start_date >= self.start
                                and self.entity[row.record_id] in prior)

    def contact_workflow(self, c, members):
        # The detector records contracts approved by the specific financial
        # approver for the rare contact. Recheck sponsor reach after refinement.
        core = set(c.evidence["core"]) & members
        if len({self.entity[m] for m in core}) < 3:
            return
        paths = [self.by_id[i] for i in c.evidence["engagements"] if i in self.by_id
                 and self.by_id[i].record_id in core]
        sponsors = defaultdict(set)
        for row in paths:
            if pd.notna(row.sponsor_employee_id):
                sponsors[row.sponsor_employee_id].add(self.entity[row.record_id])
        yield from (row for row in paths if len(sponsors[row.sponsor_employee_id]) >= 2)

    def route(self, c, members):
        # Route flags are aggregated by the detector. Require one unambiguous
        # registry record, with sustained activity in two different markets.
        paths = c.evidence["paths"]
        if not (len(paths) == 1 and c.features["undisclosed"] and c.features["sink"]):
            return []
        paid = [row for m in members.intersection(paths) for row in self.by_vendor[m]
                if pd.notna(row.market) and self.months(row) > 0]
        return [(a, b) for a, b in combinations(paid, 2) if a.market != b.market]

    def assess(self, case, row):
        members = set(row.member_record_ids.split("|"))
        tags = set(row.typology_tags.split("|"))
        candidates = [c for c in case.candidates + case.support if c.active_until is None]
        months = max((self.months(r) for m in members for r in self.by_vendor[m]), default=0)
        paths = []
        if months and OVERLAP in tags:
            paths.extend(("owner_renewal", (r,)) for r in self.owner_renewal(candidates, members))
        for c in candidates:
            if c.detector == "contact_paths" and DENSE in tags:
                paths.extend(("contact_workflow", (r,)) for r in self.contact_workflow(c, members))
            if c.detector == "opaque_routing" and ROUTE in tags:
                paths.extend(("multi_market_route", pair) for pair in self.route(c, members))

        # A qualifying contract can support its opening year and the next
        # annual review. Ongoing payments alone must not renew this forever.
        results = dict.fromkeys(MONTH_COLUMNS, 0)
        results["any_months"] = months
        refs = {}
        for rule, rows in paths:
            paid = min(map(self.months, rows))
            latest = max(r.start_date for r in rows)
            results["all_ages"] = max(results["all_ages"], paid)
            if latest >= self.start - pd.DateOffset(months=6):
                results["short_lookback"] = max(results["short_lookback"], paid)
            if latest >= self.start - pd.DateOffset(years=1) and paid > results[rule]:
                results[rule] = paid
                refs[rule] = {r.engagement_id for r in rows}
        return dict(**results, contracts="|".join(sorted(set().union(*refs.values()))))


def collect(cfg, snap, cases, queue, evidence):
    if queue.original_rank.tolist() != evidence.original_rank.tolist():
        raise ValueError("Evidence does not correspond to the supplied queue")
    graph = PaidPaths(snap, cfg)
    index = {c.rank: c for c in cases if c.rank}
    rows = []
    for row in queue.itertuples():
        case = index[row.original_rank]
        if case.window_basis != "standing":
            continue
        rows.append(dict(original_rank=row.original_rank, **graph.assess(case, row)))
    data = pd.DataFrame(rows, columns=["original_rank", *MONTH_COLUMNS, "contracts"])
    data = data.astype(dict.fromkeys(("original_rank", *MONTH_COLUMNS), "int64"))
    f = evidence[["original_rank", "window", "weight", "final_tag", "discounts"]].copy()
    return f.merge(data, on="original_rank", how="left", validate="one_to_one").fillna(
        {"contracts": "", **dict.fromkeys(MONTH_COLUMNS, 0)})


def reorder(base, ranked, activity, prior, rules=RULES, months=3, strength=.5):
    """Keep well-supported v2.2 leaders, re-evaluate all remaining scores."""
    if not (base.original_rank.tolist() == activity.original_rank.tolist()
            and sorted(ranked.original_rank) == base.original_rank.tolist()):
        raise ValueError("Inconsistent candidate identities")
    keep = activity.original_rank.le(10) & activity.discounts.eq("")
    leading = base.loc[keep].copy()
    eligible = activity.window.eq("standing") & activity.weight.lt(.5) & activity.discounts.eq("")
    signal = activity[list(rules)].ge(months).any(axis=1)
    qualified = set(activity.original_rank[eligible & signal])
    tail = ranked[~ranked.original_rank.isin(leading.original_rank)].copy()
    mask = tail.original_rank.isin(qualified)
    tail.loc[mask, "score"] += strength * (prior - tail.loc[mask, "score"]).clip(lower=0)
    tail = tail.sort_values("score", ascending=False, kind="stable")
    if len(leading) and len(tail) and tail.score.iloc[0] > 0:
        tail.score *= min(1., leading.score.iloc[-1] * .9999 / tail.score.iloc[0])
    out = pd.concat([leading, tail], ignore_index=True)
    out["case_rank"] = range(1, len(out) + 1)
    return out
