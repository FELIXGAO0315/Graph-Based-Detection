"""Experimental prioritization of frozen v2.2 review groups. No answer keys."""
from collections import defaultdict
from copy import copy
from math import ceil

import pandas as pd

from case_refinement import APPROVER, BRIDGE, DENSE, OWNER, OVERLAP, PAIR


def family_score(families):
    """A source family gets one vote, irrespective of detector count."""
    return min(2, max(0, len(set(families)) - 1))


class Evidence:
    def __init__(self, snap, cfg, registry):
        self.start = pd.Timestamp(cfg['window'][0]) if cfg['window'] else pd.Timestamp("1900-01-01")
        self.end = pd.Timestamp(cfg['snapshot'])
        v = snap.view
        if self.end != v.as_of or cfg['labels'] is not None:
            raise ValueError("Expected an unlabelled graph at the requested cutoff")
        self.entity = snap.entity_of
        vendor = v.third_parties.set_index("record_id")
        self.joined = vendor.onboarding_date.groupby(vendor.index.map(self.entity)).transform("min").to_dict()
        self.registered = defaultdict(set)
        self.identifiers = set()
        for r in registry[registry.status.eq("accepted") & ~registry.method.str.startswith("person")].itertuples():
            self.registered[r.record_id].add(r.statement_id)
            if r.method in {"registry_no", "lei"}:
                self.identifiers.add(r.record_id)
        self.sponsors, self.approvers = defaultdict(list), defaultdict(list)
        self.financial_paths = defaultdict(set)
        eng = v.tp_engagements
        eng = eng[eng.start_date.between(self.start, self.end)]
        for e in eng.dropna(subset=["sponsor_employee_id"]).itertuples():
            self.sponsors[e.record_id].append((e.sponsor_employee_id, e.start_date))
        ap = v.tp_engagement_approvals
        ap = ap[ap.approval_type.eq("financial") & ap.approver_employee_id.notna()
                & ap.approval_date.le(self.end)]
        cols = ["engagement_id", "record_id", "start_date", "sponsor_employee_id"]
        for x in ap.merge(eng[cols], on="engagement_id").itertuples():
            self.approvers[x.record_id].append((x.approver_employee_id, x.start_date))
            self.financial_paths[x.sponsor_employee_id, x.approver_employee_id].add(self.entity[x.record_id])

    def footprint(self, members, index):
        by_employee = defaultdict(set)
        for m in members:
            for employee, _ in index[m]:
                by_employee[employee].add(self.entity[m])
        return max(map(len, by_employee.values()), default=0)

    def extract(self, case, row):
        members = frozenset(row.member_record_ids.split("|"))
        entities = {self.entity[r] for r in members}
        n = len(entities)
        minimum = max(2, ceil(n / 2))
        tags = set(row.typology_tags.split("|"))
        eligible = [c for c in case.candidates + case.support
                    if len(c.members & members) * 2 >= min(len(c.members), len(members))]
        detectors = {c.detector for c in eligible}
        families, discounts, events = set(), set(), set()
        on = {self.entity[r]: self.joined[r] for r in members if self.start <= self.joined[r] <= self.end}
        dates = sorted(on.values())
        if len(dates) >= max(3, minimum) and (dates[-1] - dates[0]).days <= 60:
            families.add("onboarding")
        sp = self.footprint(members, self.sponsors)
        ap = self.footprint(members, self.approvers)
        # A shared sponsor and approver may describe the same routing path.
        # Count the workflow once, including when it yields several detectors.
        if max(sp, ap) >= minimum:
            families.add("routing")
        registrations = set().union(*(self.registered[r] for r in members))
        owners = [c for c in eligible if c.detector == "common_owner"]
        covered = max((len({self.entity[r] for r in c.members & members}) for c in owners), default=0)
        if covered >= minimum and len(registrations) >= 2:
            families.add("ownership")
        # Only count dated links that survive the boundary review. Two
        # detectors on the same ownership/sponsor path still give two sources.
        current_links, independent_sponsors = set(), set()
        repeated_authority_issue = False
        for c in eligible:
            if c.detector == "ownership_overlap":
                for kind, links in c.evidence["shared"].items():
                    for key, linked, when in links:
                        if len(entities.intersection(linked)) < minimum:
                            continue
                        if kind == "sponsor":
                            independent_sponsors.add(key)
                        if self.start <= when <= self.end:
                            current_links.add(kind)
            if c.detector == "ownership_change" and c.members <= members and self.start <= c.emerged_at <= self.end:
                families.add("ownership")
                if c.evidence['related']:
                    families.add("onboarding")
            if c.detector == "sponsor_approver_pair":
                e = c.evidence
                pair_reach = len(entities & self.financial_paths[e["sponsor"], e["approver"]])
                repeated_authority_issue |= (pair_reach >= minimum and
                                             2 * e["under_authority"] >= c.features["pair_n"])
                if e["compliance_review_gaps"] and (e["under_authority"] or e["out_of_scope"]):
                    families.add("approval_exceptions")
                    if e["unapproved_engagements"]:
                        events.add("approval_exceptions_with_missing_records")
                if tags <= {PAIR, APPROVER} and pair_reach < 2 and not e["unapproved_engagements"]:
                    discounts.add("single_current_approval")
                if tags <= {PAIR, APPROVER} and c.features["surprise"] < 2 and not e["compliance_review_gaps"]:
                    discounts.add("weak_pair_vs_peers")
            if c.detector == "bridge":
                if c.features["n_foreign"]:
                    families.add("institutions")
                elif tags == {BRIDGE}:
                    discounts.add("domestic_participation_only")
            if c.detector == "address_moves":
                families.add("location")
                events.add("address_convergence")
            if c.detector == "geography" and c.features.get("refined"):
                families.add("contract_mix")
            if c.detector == "contact_paths":
                families.add("contact")
            if c.detector == "bridge_path":
                families.add("institutions")
                events.add("foreign_link_with_financial_path")
            if c.detector == "approval_gaps":
                events.add("approval_history_and_new_gaps")
                families.add("routing")
                if APPROVER in tags:
                    families.add("approval_exceptions")
            if c.detector in {"linked_contract_end", "joint_contract_end", "sparse_payments", "post_termination"}:
                families.update(("payments", "contract_or_vendor_status"))
            if c.detector == "corridor":
                families.update(("remittance", "location"))
        if 'sponsor' in current_links and len(independent_sponsors) >= 2:
            families.add("routing")
        if 'address' in current_links or 'shared_address' in detectors:
            families.add("location")
        for c in eligible:
            if c.detector != "sponsor_concentration" or sp < minimum or ap < 2:
                continue
            anchor = c.evidence["sponsor"]
            days = defaultdict(set)
            for member in members:
                for sponsor, date in self.sponsors[member]:
                    if sponsor == anchor:
                        days[date].add(self.entity[member])
            batched = set().union(*(group for group in days.values() if len(group) >= 2))
            repeated = any(len(entities & self.financial_paths[anchor, employee]) >= 2
                           for member in members for employee, _ in self.approvers[member])
            if len(batched) >= minimum and repeated:
                events.add("coordinated_starts")
        growth_credit = 0.
        if owners and tags <= {OWNER, OVERLAP}:
            verified = len({self.entity[r] for r in members & self.identifiers})
            distinct_owner_group = (n >= 3 and len(registrations) >= n and verified >= minimum
                                    and any(c.features['declared_share'] == 0 for c in owners))
            if len(registrations) < n:
                discounts.add("limited_registry_coverage")
            if (not distinct_owner_group and not current_links and max(sp, ap) < 2
                    and case.window_basis != "standing"):
                discounts.add("no_current_operational_link")
            if case.window_basis == "grew" and not dates and not current_links:
                discounts.add("growth_removed_by_review")
            if distinct_owner_group and dates and n >= 4 and case.window_basis == "grew":
                # Restore only the growth discount still in force. Do not pay
                # twice for growth if the first pass gave the full weight.
                growth_credit = max(0., 1. - case.window_weight)
        if (tags <= {PAIR, APPROVER} and "approval_exceptions" not in families
                and not repeated_authority_issue):
            discounts.add("workflow_without_independent_exception")
        if case.window_basis == "standing":
            # Neither a historical structure nor a recurring signature
            # alone is sufficient to remove the existing time discount.
            events.clear()
        return dict(original_rank=row.case_rank, members=len(members), entities=n, registry_nodes=len(registrations),
                    current_sponsor_reach=sp, current_approver_reach=ap, new_entities=len(on),
                    families="|".join(sorted(families)), votes=family_score(families),
                    events="|".join(sorted(events)), discounts="|".join(sorted(discounts)),
                    current_links="|".join(sorted(current_links)), prior_tag=case.primary_tag,
                    final_tag=row.typology_tags.split("|")[0], window=case.window_basis,
                    detectors=len(detectors), growth_credit=growth_credit, weight=case.window_weight,
                    original_score=case.effective, before_decay=case.calibrated)


def features(snap, cfg, registry, cases, queue):
    index = {c.rank: c for c in cases if c.rank}
    graph = Evidence(snap, cfg, registry)
    return pd.DataFrame([graph.extract(index[row.case_rank], row) for row in queue.itertuples()])


def contributions(f, prior=.5):
    """Relative to the neutral v2.2 prior. Freeze unsupported historical signals."""
    credit = pd.DataFrame(index=f.index)
    credit["independent_sources"] = .10 * f.votes
    credit["event_support"] = .20 * f.events.ne("")
    credit["revised_cluster"] = .20 * ((f.final_tag == DENSE) & (f.prior_tag != DENSE) & f.votes.ge(1))
    # Restore a fraction of the distance to neutral. An already high-scoring
    # historical structure should not get a second full event bonus.
    headroom = (1. - f.original_score / prior).clip(0., 1.)
    credit["current_finding"] = .40 * headroom * (
        f.window.eq("finding") & f.current_links.ne("") & f.votes.ge(1))
    credit["restored_growth"] = f.growth_credit
    credit.loc[f.window.eq("standing")] = 0.
    credit["weak_support"] = -.20 * f.discounts.str.count(r"[^|]+").clip(upper=2)
    return credit


def adjust(queue, f, change, keep=10, strength=1., unit=.5):
    """Keep original precision for ties. Add support in prior units and discount
    weak cases proportionally. The prefix is an optional operational constraint.
    """
    if f.original_rank.tolist() != queue.case_rank.tolist() or not f.index.equals(change.index):
        raise ValueError("Queue and evidence rows differ")
    base = f.original_score
    delta = (strength * change).clip(-.5, .8)
    scores = base + delta.clip(lower=0) * unit + delta.clip(upper=0) * base
    tail = scores.iloc[keep:].sort_values(ascending=False, kind="stable")
    # One shared scale preserves all relative distances in the revised tail.
    if keep and len(tail) and tail.iloc[0] > 0:
        bound = queue.score.iloc[keep - 1]
        tail = tail * min(1., bound * .9999 / tail.iloc[0])
    order = list(range(min(keep, len(queue)))) + tail.index.tolist()
    out = queue.iloc[order].copy().rename(columns={"case_rank": "original_rank"})
    out.insert(0, "case_rank", range(1, len(out) + 1))
    out["score"] = list(queue.score.iloc[:keep]) + tail.round(8).tolist()
    return out.reset_index(drop=True)


def rerank(cases, queue, f, multiplier, decay=.95):
    """Replay the diversity and fragment penalties using final groups and labels."""
    from meridian.ranking import order

    index = {c.rank: c for c in cases if c.rank}
    if f.original_rank.tolist() != queue.case_rank.tolist():
        raise ValueError("Queue and evidence rows differ")
    revised = []
    for row, weight in zip(queue.itertuples(), multiplier):
        case = copy(index[row.case_rank])
        case.members = frozenset(row.member_record_ids.split("|"))
        case.selected_tags = tuple(row.typology_tags.split("|"))
        case.calibrated *= weight
        revised.append(case)
    ranked = order(revised, decay=decay, drop_duplicates=False)
    out = queue.set_index("case_rank").loc[[c.rank for c in ranked]].reset_index(names="original_rank")
    out.insert(0, "case_rank", range(1, len(out) + 1))
    out["score"] = [round(c.effective, 6) for c in ranked]
    out["case_score"] = [round(c.calibrated, 6) for c in ranked]
    return out
