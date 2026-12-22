"""Opt-in EXP-12 checks for the combined offline checkout. See docs/exp12.md."""

import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp12_support import RealBackend, cases, execute_case, read_rows


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            'LANGSMITH_TRACING': 'false', 'LANGCHAIN_TRACING_V2': 'false',
        }))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('Offline only')))

    def backend(self, fault=None):
        path = self.enterContext(tempfile.TemporaryDirectory())
        return self.enterContext(RealBackend(Path(path), fault, offline=True))

    def test_approval_and_rejection(self):
        from src.graph import WorkflowRuntime

        for case in cases():
            if not case.get('human_decision'):
                continue
            with self.subTest(case=case['id']):
                backend = self.backend()
                runtime = backend.runtime
                self.assertIsInstance(runtime, WorkflowRuntime)
                evidence = []
                execute_case(case, backend, evidence)
                self.assertIs(backend.runtime, runtime)
                self.assertEqual([step['writes'] for step in evidence], [0, case['expected_writes']])
                self.assertEqual([step['audit_rows'] for step in evidence], [1, 1])
                self.assertEqual(len(backend.writer_calls), case['expected_writes'])

    def test_review_retries(self):
        from src import reviewer

        original = reviewer.review_draft
        for case in cases():
            if case['id'] not in {'TS-07', 'TS-07B'}:
                continue
            with self.subTest(case=case['id']):
                decisions = []

                def observe(state, **kwargs):
                    result = original(state, **kwargs)
                    decisions.append((state['draft'], result['decision']))
                    return result

                with patch.object(reviewer, 'review_draft', observe):
                    backend = self.backend(case['fault'])
                    evidence = []
                    execute_case(case, backend, evidence)
                self.assertEqual(evidence[0]['retries'], 1)
                self.assertEqual(len(decisions), 2)
                self.assertIn('CAD 60', decisions[0][0])
                self.assertEqual(decisions[0][1], 'retry')
                if case['id'] == 'TS-07':
                    self.assertIn('CAD 40', decisions[1][0])
                    self.assertEqual(decisions[1][1], 'pass')
                else:
                    self.assertIn('CAD 60', decisions[1][0])
                    self.assertEqual(decisions[1][1], 'escalate')

    def test_thread_memory_is_local_to_scenario(self):
        first, other = self.backend(), self.backend()
        self.assertIsNot(first.runtime, other.runtime)
        initial = first.run_workflow('Show EXP001', 'same-thread')
        follow_up = 'What about its receipt?'
        self.assertEqual(other.run_workflow(follow_up, 'same-thread')['outcome'], 'escalated')
        result = first.run_workflow(follow_up, 'same-thread')
        self.assertNotEqual(initial['request_id'], result['request_id'])
        self.assertIn('EXP001', result['answer'])
        self.assertIn('receipt present', result['answer'])
        self.assertEqual(len(read_rows(first.audit)), 2)
        self.assertEqual(len(read_rows(other.audit)), 1)

    def test_wrong_cross_thread_stale_and_repeated_decisions(self):
        backend = self.backend()

        def denied(thread, token, writes=0):
            result = backend.resume_workflow('approve', thread, token)
            self.assertEqual(result['outcome'], 'escalated')
            self.assertEqual(len(backend.writer_calls), writes)
            self.assertEqual(len(read_rows(backend.submissions)), writes)

        denied('first', 'no-proposal')
        pending = backend.run_workflow('Submit EXP001', 'first')
        other = backend.run_workflow('Submit EXP003', 'second')
        stale = pending['action_id']
        denied('first', 'wrong')
        denied('second', stale)
        denied('first', other['action_id'])
        rejected = backend.resume_workflow('reject', 'first', stale)
        self.assertEqual(rejected['request_id'], pending['request_id'])
        self.assertEqual(rejected['outcome'], 'rejected')
        pending = backend.run_workflow('Submit EXP001', 'first')
        token = pending['action_id']
        self.assertNotEqual(stale, token)
        denied('first', stale)
        approved = backend.resume_workflow('approve', 'first', token)
        self.assertEqual(approved['request_id'], pending['request_id'])
        self.assertEqual(approved['outcome'], 'completed')
        denied('first', token, writes=1)
        self.assertEqual(read_rows(backend.submissions)[0]['action_id'], token)
        self.assertEqual(backend.resume_workflow('reject', 'second', other['action_id'])['outcome'],
                         'rejected')
        self.assertEqual(len(read_rows(backend.submissions)), 1)

    def test_changed_facts_after_pause(self):
        from src.tools import lookup_claim

        for updated in ('meal,36,true,5', 'meal,35,false,5', 'meal,35,true,6', 'hotel,35,true,5'):
            with self.subTest(updated=updated):
                backend = self.backend()
                original = lookup_claim('EXP001', claims_path=backend.claims)
                pending = backend.run_workflow('Submit EXP001', 'thread')
                self.assertEqual(pending['outcome'], 'awaiting_approval')
                rows = backend.claims.read_text(encoding='utf-8')
                backend.claims.write_text(rows.replace('EXP001,meal,35,true,5', 'EXP001,' + updated),
                                          encoding='utf-8')
                self.assertNotEqual(original, lookup_claim('EXP001', claims_path=backend.claims))
                result = backend.resume_workflow('approve', 'thread', pending['action_id'])
                self.assertEqual(backend.writer_calls, [('EXP001', pending['action_id'], True, original)])
                self.assertEqual(result['request_id'], pending['request_id'])
                self.assertEqual(result['outcome'], 'escalated')
                self.assertEqual(read_rows(backend.submissions), [])
                self.assertEqual([r['outcome'] for r in read_rows(backend.audit)], ['escalated'])

    def test_simultaneous_approvals_keep_both_records(self):
        backend = self.backend()
        claims = ['EXP001', 'EXP003']
        pending = [backend.run_workflow('Submit ' + claim, claim) for claim in claims]
        before = read_rows(backend.audit)
        self.assertEqual([r['outcome'] for r in before], ['awaiting_approval'] * 2)
        self.assertEqual(read_rows(backend.submissions), [])
        start = Barrier(2, timeout=10)

        def approve(thread, proposal):
            start.wait()  # Before entering any graph or storage lock.
            return backend.resume_workflow('approve', thread, proposal['action_id'])

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(approve, claims, pending))
        self.assertEqual([r['request_id'] for r in results], [p['request_id'] for p in pending])
        self.assertEqual([r['outcome'] for r in results], ['completed'] * 2)
        self.assertEqual(len(backend.writer_calls), 2)
        self.assertCountEqual(
            [(r['claim_id'], r['action_id']) for r in read_rows(backend.submissions)],
            [(claim, p['action_id']) for claim, p in zip(claims, pending)],
        )
        after = read_rows(backend.audit)
        self.assertEqual([r['outcome'] for r in after], ['completed'] * 2)
        self.assertCountEqual([(r['request_id'], r['timestamp']) for r in after],
                              [(r['request_id'], r['timestamp']) for r in before])

    def test_lost_acknowledgment(self):
        from src import ui_adapter as ui

        for decision, outcome, writes in [('approve', 'completed', 1), ('reject', 'rejected', 0)]:
            with self.subTest(decision=decision):
                backend = self.backend()
                workflow = ui.RealWorkflow(backend.runtime)
                state = ui.new_session()
                self.assertTrue(ui.submit_message(state, 'Submit EXP001', workflow))
                pending = state['latest_result']
                identity = (state['thread_id'], pending['request_id'], pending['action_id'])
                terminal = []

                def lose_response(choice, thread, action):
                    terminal.append(backend.resume_workflow(choice, thread, action))
                    raise TimeoutError

                with patch.object(workflow, 'resume_workflow', side_effect=lose_response) as resume:
                    self.assertFalse(ui.decide_pending(state, decision, workflow))
                    self.assertFalse(ui.decide_pending(state, decision, workflow))
                    self.assertEqual(terminal[0]['outcome'], outcome)
                    self.assertEqual(terminal[0]['request_id'], identity[1])
                    self.assertEqual(len(read_rows(backend.submissions)), writes)
                    # EXP-08 has no status API yet. Test EXP-10's receipt contract
                    # using only the actual result intercepted before the timeout.
                    receipt = dict(thread_id=identity[0], request_id=identity[1],
                                   action_id=identity[2], result=terminal[0])
                    for invalid in (None, dict(receipt, action_id='wrong')):
                        with patch.object(workflow, 'get_approval_status', return_value=invalid):
                            self.assertFalse(ui.check_approval_status(state, workflow))
                        self.assertEqual(state['uncertain_decision'], decision)
                        self.assertEqual((state['thread_id'], state['latest_result']['request_id'],
                                          state['pending_action_id']), identity)
                    with patch.object(workflow, 'get_approval_status', return_value=receipt) as lookup:
                        self.assertTrue(ui.check_approval_status(state, workflow))
                        lookup.assert_called_once_with(*identity)
                    resume.assert_called_once_with(decision, identity[0], identity[2])
                self.assertIsNone(state['pending_action_id'])
                self.assertIsNone(state['uncertain_decision'])
                self.assertEqual(state['history'][-1]['result']['outcome'], outcome)
                self.assertTrue(ui.submit_message(state, 'Show EXP001', workflow))
                self.assertEqual(state['latest_result']['outcome'], 'completed')
                self.assertEqual(len(backend.writer_calls), writes)
                self.assertEqual(len(read_rows(backend.submissions)), writes)
                if writes:
                    self.assertEqual(read_rows(backend.submissions)[0]['action_id'], identity[2])
