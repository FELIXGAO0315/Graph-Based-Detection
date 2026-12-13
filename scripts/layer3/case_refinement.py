"""Second pass over period-model cases. No labels or prior-period queues.

Keep the alert score fixed. Resolve membership against the as-of graph, then
choose the supported typologies for that scope. Never expand recursively.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import pandas as pd

from period_model import span

OWNER = "COMMON_BENEFICIAL_OWNER"
OVERLAP = "OWNERSHIP_OPERATIONAL_OVERLAP"
CHANGE = "OWNERSHIP_CHANGE_STRUCTURAL_SHIFT"
ROUTE = "OPAQUE_JURISDICTION_ROUTING"
DENSE = "DENSE_MULTI_RELATION_CLUSTER"
RAPID = "RAPID_ONBOARDING_LINKED"
PAIR = "SPONSOR_APPROVER_COUPLING"
APPROVER = "APPROVER_CONCENTRATION"
BRIDGE = "BRIDGE_ENTITY"
LAYERS = "LAYERED_COMPLEX_OWNERSHIP"
PATH = ["market", "sponsor_employee_id", "approver_employee_id"]


@dataclass
class Decision:
    members: frozenset
    tags: tuple
    reasons: list = field(default_factory=list)
    references: set = field(default_factory=set)
    rules: list = field(default_factory=list)

    def cite(self, rule, reason, rows=None, candidates=()):
        self.rules.append(rule)
        self.reasons.append(reason)
        if rows is not None:
            for col in ("engagement_id", "approval_id", "statement_id"):
                if col in rows:
                    self.references.update(rows[col].dropna())
        for c in candidates:
            self.references.update(c.edges)


def connected_core(groups):
    """Largest connected component of shared-approver groups, rejecting ties."""
    parts = []
    for group in groups:
        group = set(group)
        rest = []
        for p in parts:
            if group & p:
                group.update(p)
            else:
                rest.append(p)
        parts = rest + [group]
    parts.sort(key=len, reverse=True)
    if not parts or (len(parts) > 1 and len(parts[0]) == len(parts[1])):
        return set()
    return parts[0]


def registry_conflicts(matches, entity_of, protected):
    """Discard a weak link only in a direct collision with stronger identification."""
    losers = set()
    for _, g in matches[matches.status.eq("accepted")].groupby("statement_id"):
        strong = g[g.method.isin(["lei", "registry_no", "name_jurisdiction"])]
        if strong.empty:
            continue
        for r in g[g.method.eq("name_fuzzy")].itertuples():
            if (r.record_id not in protected and r.confidence < strong.confidence.max()
                    and entity_of[r.record_id] not in set(strong.record_id.map(entity_of))):
                losers.add(r.record_id)
    return losers


class Review:
    def __init__(self, snap, cfg, candidates, registry):
        from meridian.context import Context

        v = snap.view
        self.cutoff = pd.Timestamp(cfg["snapshot"])
        if (v.as_of != self.cutoff or cfg["labels"] is not None
                or cfg["ranking"]["calibration"] != "prior"):
            raise ValueError("Expected an as-of graph without a label source")
        self.start = pd.Timestamp(cfg["window"][0]) if cfg["window"] else pd.Timestamp.min
        self.entity = snap.entity_of
        self.vendors = v.third_parties.set_index("record_id")
        self.joined = self.vendors.onboarding_date
        self.entity_date = self.joined.groupby(self.joined.index.map(self.entity)).transform("min")
        self.registry = registry[~registry.method.str.startswith("person")]
        interests = v.reg_interests
        self.direct = interests[interests.party_kind.eq("person") & interests.end_date.isna()
                                & (interests.start_date.isna() | interests.start_date.le(self.cutoff))]
        ctx = Context(v, cfg)
        e = ctx.engagements
        self.eng = e[e.start_date.le(self.cutoff)].copy()
        self.eng["entity"] = self.eng.record_id.map(self.entity)
        self.first = self.eng.sort_values(["start_date", "engagement_id"]).drop_duplicates(
            ["sponsor_employee_id", "entity"])
        a = ctx.approvals
        a = a[a.approval_type.eq("financial") & a.approver_employee_id.notna()
              & a.approval_date.le(self.cutoff) & a.start_date.le(self.cutoff)]
        self.fin = a.copy()
        self.fin["entity"] = self.fin.record_id.map(self.entity)
        self.paths = self.fin.dropna(subset=PATH)
        self.by_path = self.paths.groupby(PATH).indices
        self.by_record = self.paths.groupby("record_id").indices
        self.by_vendor = defaultdict(list)
        for c in candidates:
            if c.detector in ("ownership_change", "opaque_routing"):
                for r in c.members:
                    self.by_vendor[r].append(c)

    def paths_for(self, members):
        return self.paths.iloc[[i for r in sorted(members) for i in self.by_record.get(r, ())]]

    def distinct(self, members):
        return len({self.entity[r] for r in members})

    def sponsor_window(self, d, c):
        """Extend a dense sponsor window only on a repeated financial path."""
        sp = c.evidence["sponsor"]
        seed = self.first[self.first.engagement_id.isin(c.evidence["engagements"])]
        # A steady stream through a busy sponsor and finance desk is common.
        # Extend a burst only if most arrivals came in same-day batches.
        if (seed.market.nunique() != 1 or set(seed.record_id) - d.members
                or seed.start_date.duplicated(keep=False).mean() < .5):
            return
        lo, hi = c.evidence["window"]
        pool = self.first[(self.first.sponsor_employee_id == sp) & (self.first.market == seed.market.iloc[0])]
        pool = pool[pool.start_date.between(max(self.start, hi - pd.Timedelta(days=90)),
                                           lo + pd.Timedelta(days=90))]
        core = self.fin[self.fin.engagement_id.isin(seed.engagement_id)]
        linked = self.fin[self.fin.engagement_id.isin(pool.engagement_id)
                          & self.fin.approver_employee_id.isin(core.approver_employee_id)]
        extra = linked[~linked.entity.isin(seed.entity)]
        dates = pd.concat([seed.start_date, extra.start_date])
        if extra.empty or extra.entity.nunique() > len(seed) / 2 or span(dates) > 90:
            return
        d.members |= frozenset(extra.record_id)
        d.cite("sponsor_window", f"Sponsor {sp} took on {self.distinct(d.members)} entities in "
               f"{span(dates)} days. {extra.entity.nunique()} outside the original window share a "
               "financial approver with the core.", pd.concat([core, extra]), [c])

    def burst_core(self, d, c):
        """Do not infer a separate group from missing approval rows."""
        p = self.paths_for(d.members)
        lo, hi = c.evidence["window"]
        p = p[p.sponsor_employee_id.eq(c.evidence["sponsor"])
              & p.start_date.between(lo, hi + pd.Timedelta(days=180))]
        if set(p.record_id) != d.members or self.distinct(d.members) != len(d.members):
            return
        core = connected_core(p.groupby("approver_employee_id").record_id.agg(set))
        if len(core) >= 4 and .8 * len(d.members) <= len(core) < len(d.members):
            d.members = frozenset(core)
            d.cite("burst_core", f"{len(core)} vendors in the onboarding burst of sponsor "
                   f"{c.evidence['sponsor']} are connected through shared financial approvers. "
                   "Excluded separately approved arrivals.", p, [c])

    def owner_boundary(self, d, sources):
        owner = sources["common_owner"][0]
        independent = ("ownership_change", "bridge", "shared_address", "dense_cluster", "rapid_onboarding")
        protected = set().union(*(c.members for name in independent for c in sources[name]))
        matches = self.registry[self.registry.record_id.isin(d.members)]
        weak = registry_conflicts(matches, self.entity, protected)
        if weak and self.distinct(d.members - weak) >= 2:
            d.members -= weak
            d.cite("registry_conflict", f"{self.distinct(d.members)} entities remain linked to "
                   f"{owner.evidence['person_name']} after excluding {len(weak)} weaker name "
                   "matches to registrations already identified by stronger evidence.", matches, [owner])
        # Only extend owner-led cases. A shared controller alone cannot grow
        # a corridor, ownership event or an institution bridge.
        if (OWNER not in d.tags or sources["ownership_change"] or sources["bridge"]
                or len(sources["common_owner"]) != 1 or not 2 <= len(d.members) <= 10):
            return
        p = self.paths_for(d.members)
        if p.empty:
            return
        # An ambiguous registration is supporting evidence only. Require the
        # same owner option, service, approver, market and onboarding cohort.
        if sources["shared_address"]:
            direct = self.direct[self.direct.party_sid.eq(owner.evidence["person"])]
            options = self.registry[self.registry.status.eq("candidate")
                                    & self.registry.method.eq("name_jurisdiction")
                                    & self.registry.statement_id.isin(direct.subject_sid)]
            outside = self.paths[self.paths.record_id.isin(set(options.record_id) - d.members)]
            for key, g in p.groupby(["market", "parent", "approver_employee_id"]):
                if g.entity.nunique() < 3:
                    continue
                m, service, ap = key
                others = outside[(outside.market == m) & (outside.parent == service)
                                 & (outside.approver_employee_id == ap)]
                proposed = set()
                for r in sorted(set(others.record_id)):
                    dates = g.drop_duplicates("entity").record_id.map(self.entity_date)
                    if (self.entity_date[r] >= self.start
                            and (dates - self.entity_date[r]).dt.days.abs().le(30).sum() >= 2):
                        proposed.add(r)
                if len(proposed) == 1:
                    d.members |= proposed
                    d.references.update(options[options.record_id.isin(proposed)].statement_id)
                    d.references.update(direct.statement_id)
                    d.cite("registry_option", f"One possible registration in the owner group also "
                           f"shares {m} {service} approval by {ap} and onboarding within 30 days of "
                           "two entities. Registry identity remains uncertain.",
                           pd.concat([g, others[others.record_id.isin(proposed)]]), [owner])
                    return
        # Look one hop beyond the seed. Require a recurring path or a compact
        # cohort of three new entities with a common service family.
        proposals = []
        for key, g in p.groupby(PATH):
            pool = self.paths.iloc[self.by_path[key]]
            if pool.entity.nunique() > 12:
                continue
            outside = pool[~pool.entity.isin({self.entity[r] for r in d.members})]
            if outside.empty:
                continue
            for service, seed in g.groupby("parent"):
                relevant = p[p.parent == service]
                if relevant.entity.nunique() < max(2, self.distinct(d.members) / 2):
                    continue
                others = outside[outside.parent == service]
                if g.entity.nunique() >= 2:
                    others = others[others.groupby("entity").engagement_id.transform("nunique") >= 2]
                elif self.distinct(d.members) == 2:
                    anchor = seed.start_date.min()
                    others = others[(others.start_date - anchor).dt.days.abs().le(30)]
                    cohort = pd.concat([seed, others])
                    age = (cohort.start_date - cohort.record_id.map(self.entity_date)).dt.days
                    if cohort.entity.nunique() < 3 or span(cohort.start_date) > 30 or not age.between(0, 30).all():
                        continue
                else:
                    continue
                if not others.empty and others.entity.nunique() <= self.distinct(d.members):
                    proposals.append((key, service, pd.concat([g, others]), frozenset(others.record_id)))
        if len(proposals) == 1:
            (m, sp, ap), service, support, extra = proposals[0]
            d.members |= extra
            d.cite("owner_approval_path", f"{len(extra)} additional {service} vendors connect to "
                   f"the owner group through sponsor {sp} and financial approver {ap} in {m}. "
                   "Ownership is unconfirmed for these additions.", support, [owner])

    def classify(self, d, sources):
        for c in sources["approval_gaps"]:
            a = self.fin[self.fin.approval_id.isin(c.evidence["approvals"])]
            below = a[a.ap_approver_level.lt(a.required_approver_level)
                      & a.approval_date.ge(a.ap_valid_from)
                      & (a.ap_valid_to.isna() | a.approval_date.le(a.ap_valid_to))]
            if a.entity.nunique() >= 3 and not below.empty:
                d.tags = (PAIR, APPROVER)
                d.cite("approval_authority", f"Approver {c.evidence['approver']} handled "
                       f"{a.entity.nunique()} entities for one sponsor, including {len(below)} "
                       "approval(s) below the required level during the observed role. "
                       "Missing approvals remain unattributed.", a, [c])
                return
        if sources["bridge"] and sources["layered_ownership"] and sources["ownership_overlap"]:
            for bridge in sources["bridge"]:
                for layers in sources["layered_ownership"]:
                    for overlap in sources["ownership_overlap"]:
                        if (bridge.members & layers.members & d.members and overlap.members == d.members
                                and self.distinct(d.members) >= 2):
                            d.tags = (BRIDGE, LAYERS, OVERLAP)
                            d.cite("layered_bridge", f"{bridge.reason.split(';')[0]}. The same vendor "
                                   f"has {layers.features['layers']} ownership layers. "
                                   f"{overlap.reason}", candidates=[bridge, layers, overlap])
                            return
        if self.change_tags(d, sources):
            return
        if OWNER not in d.tags or not sources["common_owner"]:
            return
        owner = sources["common_owner"][0]
        p = self.paths_for(d.members)
        n = self.distinct(d.members)
        if "owner_approval_path" in d.rules:
            d.tags = (DENSE,)
            return
        for addr in sources["shared_address"]:
            if n < 4 or self.distinct(addr.members & d.members) < n / 2:
                continue
            for ap, g in p.groupby("approver_employee_id"):
                if g.entity.nunique() >= max(3, n / 2) and self.distinct(g[g.record_id.isin(
                        addr.members & owner.members)].record_id) >= 2:
                    d.tags = (DENSE,)
                    d.cite("owner_address_approval", f"Overlapping owner and shared-address groups "
                           f"are connected by financial approver {ap} across {g.entity.nunique()} "
                           f"of {n} entities.", g, [addr, owner])
                    return
        arrivals = self.entity_date.loc[sorted(d.members)]
        if (n >= 4 and span(arrivals) <= 30 and not sources["shared_address"]
                and self.distinct(d.members & owner.members) == n and sources["ownership_overlap"]
                and not sources["dense_cluster"]):
            d.tags = (RAPID,)
            d.cite("owner_onboarding", f"{n} commonly owned entities onboarded in {span(arrivals)} "
                   f"days ending {arrivals.max().date()}, with shared operational links.",
                   candidates=[owner, *sources["ownership_overlap"]])

    def change_tags(self, d, sources):
        """Associate a smaller event with a wider case only via the same payment path."""
        changes = list(sources["ownership_change"])
        if sources["contact_paths"]:
            changes.extend(c for r in sorted(d.members) for c in self.by_vendor[r]
                           if c.detector == "ownership_change" and c.members == {r})
        for c in changes:
            if c.features["n_signals"] < 2 or not c.members <= d.members:
                continue
            routes = [r for m in sorted(c.members) for r in self.by_vendor[m]
                      if r.detector == "opaque_routing" and r.members == c.members
                      and r.emerged_at == c.emerged_at]
            if routes and len(d.members) >= 3:
                p = self.paths_for(d.members)
                p = p[(p.start_date - c.emerged_at).dt.days.between(0, 90)]
                for (_, sp, ap), g in p.groupby(PATH):
                    new = g[(g.start_date - g.record_id.map(self.entity_date)).dt.days.between(0, 30)]
                    if (new.entity.nunique() < 3 or span(new.record_id.map(self.entity_date)) > 60
                            or not set(g.record_id) & c.members or g.entity.nunique() < .75 * self.distinct(d.members)):
                        continue
                    tags = [CHANGE, ROUTE, PAIR, RAPID]
                    owners = [x for x in sources["common_owner"] if x.members == d.members]
                    if owners:
                        tags.append(OWNER)
                    if sources["contact_paths"]:
                        tags.append(DENSE)
                    d.tags = tuple(tags)
                    links = (" Registry paths indicate a common owner across the group." if owners else "")
                    if sources["contact_paths"]:
                        links += " A subset also shares a rare contact."
                    d.cite("ownership_event_path", f"Ownership change on {c.emerged_at.date()} and "
                           f"opaque routing on {len(c.members)} record(s). {new.entity.nunique()} new "
                           f"entities share sponsor {sp} and financial approver {ap} shortly afterward.{links}",
                           g, [c, routes[0], *owners, *sources["contact_paths"]])
                    return True
            if c.members == d.members and c.features["n_related"] and set(d.tags) <= {OWNER, OVERLAP}:
                d.tags = (CHANGE,)
                d.cite("ownership_event", c.reason, candidates=[c])
                return True
        return False

    def decide(self, case, boundaries=True, classify=True):
        d = Decision(case.members, case.selected_tags)
        sources = defaultdict(list)
        for c in case.candidates + case.support:
            sources[c.detector].append(c)
        if boundaries:
            if sources.get("common_owner") and OWNER in d.tags:
                self.owner_boundary(d, sources)
            elif set(sources) == {"sponsor_concentration"}:
                self.sponsor_window(d, sources["sponsor_concentration"][0])
            elif set(sources) == {"sponsor_burst"}:
                self.burst_core(d, sources["sponsor_burst"][0])
        if classify:
            self.classify(d, sources)
        return d


def conflict_reasons(cases, proposals, max_size):
    """No new near duplicates. Check simultaneously so row order cannot resolve ties."""
    previous = {c.rank: c.members for c in cases}
    changed = {k: d.members for k, d in proposals.items() if d.members != previous[k]}
    repeated = Counter(changed.values())
    blocked = {}
    for key, group in changed.items():
        if not group or len(group) > max_size:
            blocked[key] = "size"
            continue
        if repeated[group] > 1:
            blocked[key] = "duplicate proposal"
            continue
        for other, initial in previous.items():
            if other == key:
                continue
            for alt in (initial, changed.get(other, initial)):
                if not group & alt:
                    continue
                before = len(previous[key] & initial) / len(previous[key] | initial)
                after = len(group & alt) / len(group | alt)
                if after >= .8 and after > before:
                    blocked[key] = "overlap"
                    break
            if key in blocked:
                break
    return blocked


def refine(review, sub, cases, cfg, boundaries=True, classify=True):
    """Return revised cases and audit records. All scores and positions stay fixed."""
    from meridian.detectors.base import TAGS

    ranked = [c for c in cases if c.rank is not None]
    proposals = {c.rank: review.decide(c, boundaries, classify) for c in ranked}
    blocked = conflict_reasons(ranked, proposals, cfg["ranking"]["max_size"] or float("inf"))
    frame = sub.set_index("case_rank").copy()
    if len(ranked) != len(sub) or set(proposals) != set(frame.index):
        raise ValueError("Cases and queue disagree")
    audit = []
    for case in sorted(ranked, key=lambda c: c.rank):
        k = case.rank
        d = proposals[k]
        if k in blocked:
            d = review.decide(case, False, classify)
        changed = d.members != case.members or d.tags != case.selected_tags
        if not changed and k not in blocked:
            continue
        if changed:
            if not d.reasons or not d.references or set(d.tags) - set(TAGS):
                raise ValueError(f"Missing evidence or unknown tag at row {k}")
            reason = " ".join(d.reasons)
            if case.benign:
                reason += " Check for " + ", ".join(case.benign)
            frame.at[k, "member_record_ids"] = "|".join(sorted(d.members))
            frame.at[k, "typology_tags"] = "|".join(d.tags)
            frame.at[k, "reason_codes"] = reason if len(reason) <= 300 else reason[:297].rstrip() + "..."
            frame.at[k, "reason_full"] = reason
            frame.at[k, "all_tags"] = "|".join(dict.fromkeys((*case.tags, *d.tags)))
        audit.append(dict(case_rank=k, rules=d.rules, blocked=blocked.get(k),
                          blocked_rules=proposals[k].rules if k in blocked else [],
                          added=sorted(d.members - case.members), removed=sorted(case.members - d.members),
                          original_tags=case.selected_tags, revised_tags=d.tags,
                          reasons=d.reasons, references=sorted(d.references)))
    out = frame.reset_index()
    pd.testing.assert_frame_equal(out[["case_rank", "score"]], sub[["case_rank", "score"]])
    return out, audit
