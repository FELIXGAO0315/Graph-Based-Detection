"""Regression checks for complete labels, temporal evidence, and safe suppression."""
import copy
import hashlib
import json
import pickle
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from run_feedback import load_method, config_for, input_fingerprint, validate_selection, candidate_pack

BASE, DIGEST = load_method()
from meridian.scorer import evaluation_truth, prepare_submission, score
from meridian.detectors.approval import pair_emergence
from meridian.detectors.base import Candidate
from meridian.cases import Case
from meridian.ranking import rank, order
from meridian.graph import _Builder


class FeedbackRegressionTests(unittest.TestCase):
    def selection(self):
        return {"scenario": "redundant_cleanup", "code_sha256": DIGEST,
                "config": config_for(BASE, "redundant_cleanup", "VALIDATION"),
                "validation_inputs_sha256": input_fingerprint({"vendors.csv": "data-hash"}),
                "validation_labels_sha256": "label-hash"}

    def test_test_stage_accepts_the_validated_configuration_and_inputs(self):
        validate_selection(self.selection(), BASE, DIGEST, {"vendors.csv": "data-hash"}, "label-hash")

    def test_test_stage_rejects_changes_since_validation(self):
        changed = copy.deepcopy(BASE)
        changed["ranking"]["decay"] = 0.5
        variants = [(changed, DIGEST, {"vendors.csv": "data-hash"}, "label-hash"),
                    (BASE, "changed-code", {"vendors.csv": "data-hash"}, "label-hash"),
                    (BASE, DIGEST, {"vendors.csv": "changed-data"}, "label-hash"),
                    (BASE, DIGEST, {"vendors.csv": "data-hash"}, "changed-labels")]
        for args in variants:
            with self.subTest(args=args), self.assertRaises(RuntimeError):
                validate_selection(self.selection(), *args)

    def test_cached_candidates_still_export_source_checks(self):
        bundle = SimpleNamespace(input_hashes={"vendors.csv": "data-hash"})
        cfg = config_for(BASE, "baseline", "TEST", "full_dataset")
        key = hashlib.sha256(json.dumps({"code": DIGEST, "inputs": bundle.input_hashes,
                                        "snapshot": cfg["snapshot"], "cfg": cfg}, sort_keys=True).encode()).hexdigest()
        checks = pd.DataFrame([{"check": "source-warning", "status": "warn"}])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / f"full_dataset_TEST_{key[:16]}.pickle").write_bytes(pickle.dumps({"cached": True}))
            with patch("meridian.checks.run_checks", return_value=checks), patch("run_feedback.OUT", folder / "results"):
                self.assertEqual(candidate_pack(bundle, "full_dataset", "TEST", BASE, DIGEST, folder), {"cached": True})
            saved = pd.read_csv(folder / "results/checks/full_dataset_TEST.csv")
            pd.testing.assert_frame_equal(saved, checks)

    def test_full_membership_preserved_even_when_all_members_are_late(self):
        labels = pd.DataFrame({"case_id": ["early", "late"], "members": [frozenset(['A','B']),frozenset(['C'])]})
        vendors = pd.DataFrame({"record_id": ['A','B','C'], "onboarding_date": pd.to_datetime(['2020-01-01','2026-01-01','2026-01-01'])})
        full = evaluation_truth(labels)
        diagnostic = evaluation_truth(labels, membership="as_of", third_parties=vendors, cutoff="2025-06-30")
        self.assertEqual(full.members.tolist(), labels.members.tolist())
        self.assertEqual(len(diagnostic), 2)
        self.assertEqual(diagnostic.members.iloc[1], frozenset())
        self.assertEqual(labels.members.iloc[0], frozenset(['A','B']))

    def test_late_members_change_iou_without_changing_predictions(self):
        sub = prepare_submission(pd.DataFrame({"case_rank":[1],"member_record_ids":['A|B'],"typology_tags":['T']}))
        truth = pd.DataFrame({"case_id":['case'],"members":[frozenset('ABCDE')],"tags":[frozenset(['T'])]})
        self.assertEqual(score(sub,truth)['recall'],0)
        truth['members']=[frozenset('AB')]
        self.assertEqual(score(sub,truth)['recall'],1)

    def roles(self, end=None):
        return pd.DataFrame({"employee_id":['s','a'],"valid_from":pd.to_datetime(['2024-08-02','2021-07-22']),
                             "valid_to":pd.to_datetime([end,None])})

    def test_role_start_needs_an_observed_event(self):
        dates=pd.to_datetime(['2010-09-25','2011-09-25','2015-06-27','2017-06-26','2020-03-23','2023-06-28','2025-06-23'])
        inferred,audit=pair_emergence(dates,self.roles(),'s','a')
        self.assertEqual(inferred,pd.Timestamp('2025-06-23'))
        self.assertEqual(audit['raw_pair_date'],'2020-03-23')
        self.assertEqual(audit['approvals_in_both_roles'],1)
        legacy,_=pair_emergence(dates,self.roles(),'s','a',mode='legacy')
        self.assertEqual(legacy,pd.Timestamp('2024-08-02'))

    def test_no_joint_role_event_does_not_invent_a_new_date(self):
        dates=pd.date_range('2020-01-01',periods=5)
        actual,audit=pair_emergence(dates,self.roles(),'s','a')
        self.assertEqual(actual,dates[-1])
        self.assertEqual(audit['date_basis'],'fifth_approval_no_joint_role_event')

    def test_expired_role_and_missing_role_do_not_move_date(self):
        dates=list(pd.date_range('2020-01-01',periods=5))+[pd.Timestamp('2025-06-23')]
        self.assertEqual(pair_emergence(dates,self.roles('2024-12-31'),'s','a')[0],dates[4])
        self.assertEqual(pair_emergence(dates,self.roles(),'missing','a')[0],dates[4])

    def case(self, members, detector='shared_address', edges=('e1',), when='2025-01-01', value=.5):
        c=Candidate(frozenset(members),('SHARED_ADDRESS',),1,pd.Timestamp(when),detector,'evidence',edges=edges)
        return Case(c.members,c.tags,1,c.emerged_at,candidates=[c],calibrated=value,selected_tags=c.tags)

    def test_weak_only_filter_preserves_independent_corroboration(self):
        weak=self.case('AB',detector='approver_hub')
        supported=self.case('CD',detector='approver_hub')
        supported.support.append(self.case('CD',detector='shared_address').lead)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            output=rank([weak,supported],{'weak_only_detectors':['approver_hub','portfolio_spikes']})
        self.assertEqual(output.member_record_ids.tolist(),['C|D'])
        self.assertEqual(len(output.dropped),1)

    def test_subset_without_new_evidence_removed_but_distinct_evidence_preserved(self):
        parent=self.case('ABCD',edges=('e1','e2'),value=1)
        redundant=self.case('A',edges=('e1',),value=.2)
        novel=self.case('B',edges=('new',),value=.2)
        later=self.case('C',edges=('e1',),when='2020-01-01',value=.2)
        output=order([parent,redundant,novel,later],drop_duplicates=True,drop_redundant_subsets=True)
        self.assertNotIn(redundant,output)
        self.assertIn(novel,output)
        self.assertIn(later,output)

    def test_edge_ids_keep_legacy_none_serialization(self):
        builder=_Builder('test')
        builder.node('v','VendorRecord','v','test')
        builder.edge('v','PART_OF','e','resolution','r')
        _,edges=builder.frames()
        expected='E'+hashlib.sha1(b'v|PART_OF|e|None|resolution|r|{}').hexdigest()[:16]
        self.assertEqual(edges.edge_id.iloc[0],expected)


if __name__=='__main__':
    unittest.main()
