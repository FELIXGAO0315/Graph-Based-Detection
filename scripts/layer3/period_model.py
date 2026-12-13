"""Period-specific extensions to the frozen v2.1 graph, before assembly and ranking.

Inputs are the original detector hits, the entity map, and the same as-of
operational view. No labels, historical queues, or previous ranks are inputs.
"""
from dataclasses import replace
from math import log2
from types import SimpleNamespace

import pandas as pd


# Relative evidence weights on the v2.1 prior scale. These are not probabilities.
PRIORS = {
    "address_moves": .60, "joint_contract_end": .60, "linked_contract_end": .60,
    "approval_gaps": .55, "sparse_payments": .55, "bridge_path": .55,
    "contact_paths": .40,
}


def span(dates):
    return (dates.max() - dates.min()).days


def sponsor_event(c, engagements, joined, minimum):
    """Date the selected group, not the first burst in the sponsor's career."""
    w = engagements.loc[c.evidence["engagements"]]
    dates = w.start_date.sort_values()
    if (dates.iloc[0], dates.iloc[-1]) != c.evidence["window"]:
        raise ValueError("Sponsor evidence and selected window disagree")
    reached = dates.iloc[minimum - 1]
    available = w[["start_date", "observed_at"]].max(axis=1).sort_values().iloc[minimum - 1]
    age = (w.start_date - w.record_id.map(joined)).dt.days
    return replace(c, emerged_at=reached,
                   evidence={**c.evidence, "first_historical_reach": c.emerged_at,
                             "group_reached": reached, "threshold_observed": available},
                   features={**c.features, "span_days": span(dates),
                             "new_share": float(age.between(0, 60).mean())})


class PeriodEvidence:
    def __init__(self, view, entity_of, cfg):
        from meridian.context import Context

        self.view = view
        self.entity_of = entity_of
        self.start = pd.Timestamp(cfg["window"][0]) if cfg["window"] else pd.Timestamp("1900-01-01")
        self.end = pd.Timestamp(cfg["snapshot"])
        if self.end != view.as_of:
            raise ValueError("Detector snapshot differs from operational view")
        self.minimum = cfg["params"]["sponsor"]["min_new"]
        self.days = cfg["params"]["sponsor"]["window_days"]
        self.geo_min = cfg["params"]["geography"]["min_new"]
        self.vendors = view.third_parties.set_index("record_id", drop=False)
        self.joined = self.vendors.onboarding_date
        self.entity_joined = self.joined.groupby(self.vendors.record_id.map(entity_of)).transform("min")
        # Reuse the notebook's taxonomy crosswalk, including ambiguous v1 codes.
        e = Context(view, cfg).engagements
        self.eng = e[e.start_date.le(self.end)].set_index("engagement_id", drop=False)
        first = self.eng[self.eng.cat_flags_possible.map(lambda flags: "int" in flags)]
        self.first = first.assign(entity=first.record_id.map(entity_of)).sort_values(
            "start_date").drop_duplicates("entity")
        ap = view.tp_engagement_approvals
        self.fin = ap[ap.approval_type.eq("financial") & ap.approval_date.le(self.end)]
        self.paths = self.eng.reset_index(drop=True).merge(
            self.fin[["engagement_id", "approval_id", "approval_date", "approver_employee_id"]],
            on="engagement_id"
        ).dropna(subset=["approver_employee_id", "sponsor_employee_id"])

    def current_activity(self, require_new):
        """A payment must be on the qualifying contract, not just the same vendor."""
        p = self.view.tp_payments_monthly
        p = p[p.month.between(self.start, self.end) & p.amount_usd.gt(0)]
        if require_new:
            started = self.eng[self.eng.start_date.ge(self.start)]
            starts = p.engagement_id.map(started.start_date)
            p = p[p.month.ge(starts.dt.to_period("M").dt.to_timestamp())]
        return set(p.record_id)

    def distinct(self, records):
        return len({self.entity_of[r] for r in records})

    def moves(self):
        """Convergence of established entities at a still-shared location."""
        from meridian.detectors.base import Candidate
        from meridian.detectors.shared_address import BENIGN_TYPES
        from meridian.resolution import normalise_addresses

        a = normalise_addresses(self.view)
        a = a[a.valid_from.le(self.end) & a.valid_to.isna() & a.raw_address.notna()].copy()
        a["entity"] = a.record_id.map(self.entity_of)
        a["age"] = (a.valid_from - a.record_id.map(self.joined)).dt.days
        for key, g in a[a.duplicated("addr_key", keep=False)].groupby("addr_key"):
            n = g.entity.nunique()
            arrivals = g.groupby("entity").valid_from.min()
            if not 2 <= n <= 15 or arrivals.max() < self.start or span(arrivals) > 180:
                continue
            if not g.age.ge(90).all():
                continue
            kinds = set(g.address_type.dropna())
            if n == 2 and not kinds.intersection({"commercial", "residential"}):
                continue
            groups = self.vendors.loc[g.record_id, "declared_parent_group"].value_counts()
            if len(groups) and groups.iloc[0] > n / 2:
                continue
            kind = ", ".join(sorted(kinds)) or "unclassified"
            caveat = " (shared-office use possible)" if kinds & BENIGN_TYPES else ""
            yield Candidate(g.record_id, ("SHARED_ADDRESS",), log2(n + 1) + 1 - span(arrivals) / 180,
                            arrivals.max(), "address_moves",
                            f"{n} established entities converged on one {kind} address in "
                            f"{span(arrivals)} days ending {arrivals.max().date()}{caveat}",
                            evidence={"address_key": key, "arrivals": arrivals.to_dict()},
                            features={"entity_count": n, "span_days": span(arrivals)})

    def payments(self):
        """Compare observed, positive monthly totals within each engagement."""
        from meridian.detectors.base import Candidate

        p = self.view.tp_payments_monthly
        monthly = p.groupby(["engagement_id", "month"], as_index=False).amount_usd.sum()
        eng = self.eng.reset_index(drop=True)
        m = monthly.merge(eng, on="engagement_id")
        m = m[(m.month >= m.start_date.dt.to_period("M").dt.to_timestamp()) &
              (m.end_date.isna() | (m.month <= m.end_date)) & m.amount_usd.gt(0)].copy()
        if m.empty:
            return
        amounts = m.groupby("engagement_id").amount_usd
        m["ratio"] = m.amount_usd / amounts.transform("median")
        m["observations"] = amounts.transform("size")
        x = m.loc[amounts.idxmax()].copy()
        x = x[x.end_date.between(self.start, self.end)]
        x["finish"] = x.end_date.dt.to_period("M")

        # A common sponsor and exact end day provide independent evidence
        # for including contracts without sufficient monthly observations.
        keys = ["market", "sponsor_employee_id", "end_date"]
        cohorts = x[x.groupby(keys).record_id.transform("nunique").between(3, 15)]
        for (market, sponsor, end), g in cohorts.groupby(keys):
            if span(g.start_date) > 120 or self.distinct(g.record_id) < 3:
                continue
            strong = g[g.observations.ge(4) & g.ratio.ge(1.5)]
            for month, peaks in strong.groupby("month"):
                n = self.distinct(peaks.record_id)
                if n < 2 or n * 2 < self.distinct(g.record_id):
                    continue
                yield Candidate(g.record_id, ("ACTIVITY_TIMING_CONCENTRATION",), n,
                                end, "joint_contract_end",
                                f"{market} sponsor {sponsor}: {g.record_id.nunique()} vendors' contracts "
                                f"end {end.date()}, {n} entities peak in {month:%Y-%m} at >=1.5x median",
                                evidence={"engagements": sorted(g.engagement_id),
                                          "peaks": sorted(peaks.engagement_id), "month": month})
                break

        # Different sponsors: require a synchronized pair AND a third vendor
        # connected by sponsor, exact end date and the same service family.
        peaks = x[x.observations.ge(4) & x.ratio.ge(2) & x.month.ge(self.start)]
        keys = ["market", "finish", "cat_primary", "month"]
        for (market, finish, cat, month), seed in peaks[peaks.duplicated(keys, False)].groupby(keys):
            if seed.sponsor_employee_id.nunique() < 2 or self.distinct(seed.record_id) < 2:
                continue
            extra = x[(x.market == market) & (x.finish == finish) & (x.parent == seed.parent.iloc[0])
                      & x.end_date.isin(seed.end_date) & x.sponsor_employee_id.isin(seed.sponsor_employee_id)
                      & ~x.record_id.isin(seed.record_id)]
            g = pd.concat([seed, extra])
            if self.distinct(g.record_id) <= self.distinct(seed.record_id) or span(g.start_date) > 120:
                continue
            if len(g) > 15:
                continue
            yield Candidate(g.record_id, ("ACTIVITY_TIMING_CONCENTRATION",), self.distinct(seed.record_id),
                            g.end_date.max(), "linked_contract_end",
                            f"{market}: {self.distinct(seed.record_id)} {cat} entities across sponsors peak "
                            f"in {month:%Y-%m} at >=2x median, {extra.record_id.nunique()} related vendor(s) "
                            f"share sponsor and end day with the group in {finish}",
                            evidence={"engagements": sorted(g.engagement_id),
                                      "peaks": sorted(seed.engagement_id), "month": month})

        # No zero imputation. A sparse series is an observation gap to verify.
        counts = m.groupby("engagement_id").month.agg(["size", "max"])
        active = eng[eng.end_date.isna() & eng.start_date.between(
            self.start, self.end - pd.Timedelta(days=270))].join(counts, on="engagement_id")
        active = active[active.record_id.map(self.vendors.terminated_date).isna()]
        peers = active.groupby(["contract_type", "cat_primary"])["size"]
        active = active.assign(median_months=peers.transform("median"), pool=peers.transform("count"))
        for row in active[active["size"].le(2) & active.pool.ge(5) & active.median_months.ge(6)
                          & (self.end - active["max"]).dt.days.ge(180)].itertuples():
            yield Candidate([row.record_id], ("ACTIVITY_TIMING_CONCENTRATION",), row.median_months / row.size,
                            self.end, "sparse_payments",
                            f"{row.engagement_id}: {int(row.size)} positive months vs median "
                            f"{row.median_months:g} across {row.pool} active {row.cat_primary} "
                            f"{row.contract_type} contracts, check reporting completeness",
                            evidence={"engagements": [row.engagement_id], "last_month": row.max})

    def approval_gaps(self):
        """Missing financial rows and recorded approvals are separate edge sets."""
        from meridian.detectors.base import Candidate

        missing = self.eng[~self.eng.index.isin(self.fin.engagement_id) &
                           self.eng.start_date.ge(self.start)]
        for (sp, market), gaps in missing.groupby(["sponsor_employee_id", "market"]):
            if self.distinct(gaps.record_id) < 2 or span(gaps.start_date) > 90:
                continue
            prior = self.paths[(self.paths.sponsor_employee_id == sp) & (self.paths.market == market)
                               & (self.paths.start_date < gaps.start_date.min())
                               & (self.paths.approval_date < gaps.start_date.min())]
            counts = prior.groupby("approver_employee_id").engagement_id.nunique()
            if counts.empty or counts.max() < max(3, 0.5 * prior.engagement_id.nunique()):
                continue
            if counts.eq(counts.max()).sum() > 1:
                continue
            approver = counts.idxmax()
            core = prior[prior.approver_employee_id == approver]
            members = set(core.record_id) | set(gaps.record_id)
            if len(members) > 15 or self.distinct(core.record_id) < 3:
                continue
            yield Candidate(members, ("SPONSOR_APPROVER_COUPLING",), counts.max() / len(prior),
                            gaps.start_date.max(), "approval_gaps",
                            f"{market} sponsor {sp}: {counts.max()} prior contracts routed to {approver}, "
                            f"{len(gaps)} recent contracts have no financial approval row "
                            "(approver unknown)",
                            evidence={"sponsor": sp, "approver": approver,
                                      "approvals": sorted(core.approval_id),
                                      "confirmed": sorted(core.engagement_id),
                                      "missing": sorted(gaps.engagement_id)})

    def contact_paths(self):
        """Rare contact, shared financial approver and at least one repeated sponsor."""
        from meridian.detectors.base import Candidate
        from meridian.resolution import normalise_contacts

        contacts = normalise_contacts(self.view)
        contacts["entity"] = contacts.record_id.map(self.entity_of)
        for column in ["phone_key", "domain_key"]:
            small = contacts[contacts.groupby(column).entity.transform("nunique").between(3, 10)]
            paths = self.paths.merge(small, on="record_id")
            for (key, market, ap), g in paths.groupby([column, "market", "approver_employee_id"]):
                core = set(g.record_id)
                if self.distinct(core) < 3 or g.groupby("sponsor_employee_id").entity.nunique().max() < 2:
                    continue
                declared = self.vendors.loc[sorted(core), "declared_parent_group"].value_counts()
                if len(declared) and declared.iloc[0] >= len(core) / 2:
                    continue
                # Extend only a compact common path, never a whole employee portfolio.
                linked = g
                if g.sponsor_employee_id.nunique() == 1 and span(g.start_date) <= 90:
                    sp = g.sponsor_employee_id.iloc[0]
                    linked = self.paths[(self.paths.market == market) & (self.paths.approver_employee_id == ap)
                                        & (self.paths.sponsor_employee_id == sp)
                                        & self.paths.start_date.between(g.start_date.min(), g.start_date.max())]
                if linked.record_id.nunique() > 15:
                    continue
                latest = max(linked.start_date.max(), linked.approval_date.max())
                if latest < self.start and not linked.end_date.isna().any():
                    continue
                yield Candidate(linked.record_id, ("DENSE_MULTI_RELATION_CLUSTER",), self.distinct(core),
                                latest, "contact_paths",
                                f"{market}: {len(core)} vendors share a rare {column.split('_')[0]} and "
                                f"financial approver {ap}, with a repeated sponsor and "
                                f"{linked.record_id.nunique() - len(core)} additional same-path vendors",
                                evidence={"contact": key, "kind": column.split("_")[0],
                                          "core": sorted(core), "approver": ap,
                                          "approvals": sorted(linked.approval_id),
                                          "engagements": sorted(linked.engagement_id)})

    def bridges(self, candidates):
        """Require the outlier to connect both local and foreign institutions."""
        from meridian.detectors.base import Candidate

        links = self.view.tp_institution_links
        links = links[links.link_type.isin(["SERVES", "SITE_OF"]) & links.valid_to.isna()]
        country = self.view.healthcare_institutions.set_index("institution_id").country
        covered = {r for c in candidates if c.detector == "bridge" for r in c.members}
        for c in candidates:
            if c.detector != "entity_outlier" or "foreign_links" not in c.evidence["drivers"]:
                continue
            for r in sorted(c.members - covered):
                loc = links[links.record_id == r]
                countries = loc.institution_id.map(country)
                home = self.vendors.at[r, "country"]
                foreign = loc[countries.ne(home) & countries.notna()]
                if (not countries.eq(home).any() or foreign.empty or
                        foreign.valid_from.max() < self.start or loc.institution_id.nunique() < 3):
                    continue
                # Related entities must share the full financial path, service family
                # and an onboarding window. Do not attribute the foreign links to them.
                paths = self.paths[self.paths.start_date.ge(self.start) & self.paths.parent.notna()]
                keys = ["market", "parent", "sponsor_employee_id", "approver_employee_id"]
                same = paths.merge(paths.loc[paths.record_id == r, keys].drop_duplicates(), on=keys)
                same = same[(same.record_id.map(self.joined) - self.joined[r]).dt.days.abs().le(30)]
                if same.empty or self.joined[r] < self.start or self.distinct(same.record_id) > 5:
                    continue
                yield Candidate(same.record_id, ("BRIDGE_ENTITY",), c.score,
                                max(loc.valid_from.max(), same.start_date.max(), same.approval_date.max()),
                                "bridge_path",
                                f"{r} connects domestic and foreign institutions ({len(foreign)} foreign "
                                f"links), {same.record_id.nunique() - 1} co-onboarded vendors share "
                                "a sponsor, financial approver and service family",
                                evidence={"links": sorted(loc.link_id), "anchor": r,
                                          "approvals": sorted(same.approval_id),
                                          "engagements": sorted(same.engagement_id)})

    def geography(self, c):
        """Look for a common contracting pattern across different services."""
        g = self.eng.loc[c.evidence["engagements"]]
        past = self.first[(self.first.start_date < c.evidence["window_start"]) &
                          self.first.record_id.map(self.vendors.country).eq(c.evidence["market"])]
        counts = g.contract_type.value_counts()
        if len(past) < 5 or len(counts) < 2 or counts.iloc[0] <= len(g) / 2:
            return c
        kind = counts.index[0]
        old = past.contract_type.value_counts()
        core = g[g.contract_type == kind]
        if (self.distinct(core.record_id) < self.geo_min or core.cat_primary.nunique() < 2
                or core.sponsor_employee_id.nunique() < 2
                or len(core) / len(g) <= old.get(kind, 0) / len(past)):
            return c
        return replace(c, members=core.record_id, emerged_at=core.start_date.sort_values().iloc[self.geo_min - 1],
                       active_until=core.start_date.max(), score=log2(len(core)) + log2(c.features["ratio"]),
                       reason=f"{len(core)} of {len(g)} new intermediaries in {c.evidence['market']} "
                              f"share {kind} across services and sponsors, vs "
                              f"{old.get(kind, 0)} of {len(past)} earlier intermediaries",
                       evidence={**c.evidence, "engagements": sorted(core.engagement_id),
                                 "previous_counts": old.to_dict(), "current_counts": counts.to_dict()},
                       features={"n_new": len(core), "refined": True}, edges=())

    def extend(self, candidates, groups):
        out = []
        for c in candidates:
            if c.detector == "sponsor_concentration":
                c = sponsor_event(c, self.eng, self.entity_joined, self.minimum)
            if groups and c.detector == "geography" and c.active_until >= self.start:
                c = self.geography(c)
            out.append(c)
        if groups:
            out.extend(self.moves())
            out.extend(self.payments())
            out.extend(self.approval_gaps())
            # Contact paths fill gaps. Do not grow an existing typed ownership
            # group or dense cluster merely because some members share a domain.
            known = [c.members for c in candidates if c.detector in {"common_owner", "dense_cluster"}]
            out.extend(c for c in self.contact_paths() if not any(
                2 * len(s & c.members) >= len(s | c.members) for s in known))
            out.extend(self.bridges(candidates))
        return out


def attach_edges(candidates, edges):
    """Resolve new or changed evidence against the original canonical edge IDs."""
    eng = edges[edges.source_table == "tp_engagements"]
    ap = edges[edges.relation_type == "APPROVED_BY"]
    addresses = edges[(edges.relation_type == "LOCATED_AT") & edges.valid_to.isna()]
    contact = edges[edges.relation_type == "HAS_CONTACT"]
    for c in candidates:
        if c.detector not in PRIORS and not c.features.get("refined"):
            continue
        e = c.evidence
        ids = e.get("engagements", e.get("confirmed", []) + e.get("missing", []))
        support = eng.loc[eng.source_record_id.isin(ids), "edge_id"].tolist()
        if "approvals" in e:
            routed = ap[ap.source_record_id.isin(e["approvals"])]
            if set(routed.source_record_id) != set(e["approvals"]):
                raise ValueError(f"Missing financial approval edges for {c.detector}")
            support += routed.edge_id.tolist()
        if "contact" in e:
            support += contact.loc[contact.target_node_id.eq(e["kind"] + ":" + e["contact"])
                                   & contact.source_record_id.isin(e["core"]), "edge_id"].tolist()
        if "address_key" in e:
            support += addresses.loc[addresses.target_node_id.eq("address:" + e["address_key"])
                                     & addresses.source_node_id.isin(["vendor:" + r for r in c.members]),
                                     "edge_id"].tolist()
        if "links" in e:
            support += edges.loc[edges.source_table.eq("tp_institution_links")
                                 & edges.source_record_id.isin(e["links"]), "edge_id"].tolist()
        if not support:
            raise ValueError(f"No graph support for {c.detector}")
        c.edges = tuple(sorted(set(support)))


def business_context(c):
    """One broad integration event can cover unrelated groups across all markets.

    Keep the caveat in the evidence. Do not automatically halve the score of
    a localized, independently supported burst solely for calendar overlap.
    """
    notes = list(dict.fromkeys(c.benign))
    localized = (c.detector == "sponsor_burst" or c.features.get("refined") or
                 (c.detector == "sponsor_concentration" and c.features["new_share"] >= .5))
    if localized:
        review = [b for b in notes if "acquisition integration" in b.lower()]
        if review:
            return replace(c, benign=[b for b in notes if b not in review],
                           evidence={**c.evidence, "calendar_context": review},
                           reason=c.reason + " | check calendar: " + ", ".join(review))
    return replace(c, benign=notes) if len(notes) != len(c.benign) else c


def priority(case, active, days):
    """Adjust v2.1 weights before diversity decay and overlap suppression."""
    ds = {c.detector for c in case.candidates}
    if case.window_basis == "standing":
        unusual = ("corridor" in ds or "contact_paths" in ds or
                   {"layered_ownership", "entity_outlier"} <= ds or
                   any(c.features.get("undisclosed") and c.features.get("sink") for c in case.candidates))
        if unusual and case.members & active:
            return .65, "structural signal with current activity"
    elif case.window_basis == "finding" and "address_moves" in ds:
        return 1.0, "concurrent moves"
    elif case.window_basis == "grew":
        if len(ds) == 1 or any(c.detector == "sponsor_concentration" and
                               len(c.members & case.members) < .75 * len(case.members) for c in case.candidates):
            return .85, "limited support for growth"
    elif ds == {"sponsor_concentration"}:
        f = case.candidates[0].features
        # Broad windows of existing suppliers are weaker than compact new arrivals.
        return min(1., .5 + .5 * f["new_share"] + .5 * (1 - f["span_days"] / days)), "sponsor arrivals"
    elif "contact_paths" in ds:
        expanded = any(c.detector == "contact_paths" and len(c.evidence["core"]) < len(c.members)
                       for c in case.candidates)
        return (1.2, "compact approval path") if expanded else (.85, "contact path")
    return case.window_weight, case.window_basis


def predict(snapshot, cfg, stage="period"):
    """Run one of the nested ablations on exactly the same snapshot."""
    from meridian.run import assemble_and_rank
    from meridian.ranking import rank

    if stage not in {"v2.1", "dates", "groups", "any_payment", "period"}:
        raise ValueError(stage)
    if cfg["labels"] is not None or cfg["ranking"]["calibration"] != "prior":
        raise ValueError("Period inference must be label-free")
    if snapshot.view.as_of != pd.Timestamp(cfg["snapshot"]):
        raise ValueError("Detector snapshot differs from operational view")
    vendors = snapshot.view.third_parties.set_index("record_id", drop=False)
    ctx = SimpleNamespace(vendors=vendors, entity_of=snapshot.entity_of)
    candidates = snapshot.candidates
    if stage != "v2.1":
        evidence = PeriodEvidence(snapshot.view, snapshot.entity_of, cfg)
        candidates = evidence.extend(candidates, groups=stage != "dates")
        if stage != "dates":
            attach_edges(candidates, snapshot.edges)
    rerank = stage in {"any_payment", "period"}
    if rerank:
        candidates = [business_context(c) for c in candidates]
    sub, cases = assemble_and_rank(candidates, cfg, ctx)
    if rerank:
        active = evidence.current_activity(require_new=stage == "period")
        for case in cases:
            case.window_weight, case.priority_basis = priority(case, active, evidence.days)
        rc = cfg["ranking"]
        sub = rank(cases, {**rc, "detector_priors": {**rc["detector_priors"], **PRIORS}})
    return sub, cases, candidates, ctx
