import argparse
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp12_support import (ROOT, Blocked, MockBackend, RealBackend, cases,
                           execute_case, check_result, mask, read_rows)


class ScenarioTests(unittest.TestCase):
    def test_all_mock_scenarios(self):
        for case in cases():
            with self.subTest(case=case['id']), tempfile.TemporaryDirectory() as path:
                with MockBackend(Path(path), case.get('fault')) as backend:
                    execute_case(case, backend, [])

    def test_unknown_citation_fails(self):
        case = cases()[0]
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            result = backend.run_workflow(case['message'], 'mock-thread')
            result['sources'].append('POL-NOT-RETRIEVED')
            with self.assertRaisesRegex(AssertionError, 'Citation not retrieved'):
                check_result(result, case, backend, [], 'answered')

    def test_wrong_route_fails(self):
        case = cases()[0]
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            result = backend.run_workflow(case['message'], 'mock-thread')
            result['route'] = 'claim_lookup'
            with self.assertRaisesRegex(AssertionError, 'Wrong route'):
                check_result(result, case, backend, [], 'answered')

    def test_wrong_write_count_fails(self):
        case = cases()[0]
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            backend.submissions.write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(AssertionError, 'Wrong number of submission rows'):
                execute_case(case, backend, [])

    def test_no_double_mock_resume(self):
        with tempfile.TemporaryDirectory() as path, MockBackend(Path(path)) as backend:
            pending = backend.run_workflow('Submit EXP001', 'thread-1')
            backend.resume_workflow('approve', 'thread-1', pending['action_id'])
            with self.assertRaises((KeyError, ValueError)):
                backend.resume_workflow('approve', 'thread-1', pending['action_id'])
            self.assertEqual(len(read_rows(backend.submissions)), 1)


def safe_token(value):
    # Reports include only ordinary synthetic route/node/document labels, no free-text answers.
    value = str(value)
    return value if re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', value) and mask(value) == value and not re.search(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b', value) else '[REDACTED]'


def run_report(mode, label):
    factory = RealBackend if mode == 'real' else MockBackend
    rows = []
    trace = None
    for case in cases():
        evidence = []
        status, reason = 'PASS', 'All assertions matched.'
        try:
            with tempfile.TemporaryDirectory() as path, factory(Path(path), case.get('fault')) as backend:
                execute_case(case, backend, evidence)
        except Blocked as exc:
            status, reason = 'BLOCKED', str(exc)
        except AssertionError as exc:
            status, reason = 'FAIL', str(exc)
        except Exception as exc:
            status, reason = 'FAIL', 'Unexpected ' + type(exc).__name__ + '; inspect locally.'
        actual = ' → '.join(safe_token(item['route']) + '/' + safe_token(item['outcome']) + f" (writes={item['writes']})" for item in evidence) or 'No response'
        rows.append((case['id'], status, case['expected_route'] + '/' + case['expected_outcome'], actual, reason))
        print(case['id'], status, reason)
        if case['id'] == 'TS-03' and status == 'PASS':
            trace = [{k: [safe_token(v) for v in item[k]] if isinstance(item[k],list) else (item[k] if k=='writes' else safe_token(item[k])) for k in ('route','outcome','sources','trace','writes')} for item in evidence]
    out = ROOT / 'runtime'
    out.mkdir(exist_ok=True)
    report = out / f'exp12_{mode}_{label}_results.md'
    text = [f'# EXP-12 — {mode.upper()} scenario results ({label})', '', 'Mock only: not evidence of real application behavior.' if mode=='mock' else 'Integrated test observations; BLOCKED is not a pass.', '', '| ID | Status | Expected route/outcome | Actual route/outcome | Notes |', '|---|---|---|---|---|']
    for row in rows:
        text.append('| ' + ' | '.join(str(x).replace('|','/').replace('\n',' ') for x in row) + ' |')
    passed = sum(row[1]=='PASS' for row in rows)
    text.extend(['',f'Passed: {passed}/{len(rows)}. Failed: {sum(row[1]=="FAIL" for row in rows)}. Blocked: {sum(row[1]=="BLOCKED" for row in rows)}.'])
    report.write_text('\n'.join(text)+'\n', encoding='utf-8')
    trace_path = out / f'exp12_{mode}_{label}_trace.md'
    trace_path.unlink(missing_ok=True)
    if trace is not None:
        trace_path.write_text(f'# {mode.upper()} TS-03 — {label}\n\nSynthetic request: Submit EXP001; decision: approve.\n\n' + ('Mock evidence only.\n\n' if mode=='mock' else 'Actual integrated scenario trace (sanitized structured fields).\n\n') + '```json\n'+json.dumps(trace,indent=2)+'\n```\n',encoding='utf-8')
    print(f'{passed}/{len(rows)} scenarios passed. Report: {report.relative_to(ROOT)}')
    return 0 if passed == len(rows) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['mock','real'], default='mock')
    parser.add_argument('--label', default='baseline', choices=['baseline','improved'])
    parser.add_argument('--confirm-test-checkout', action='store_true', help='Confirm isolated test checkout and real graph storage configuration reviewed')
    args = parser.parse_args()
    if args.mode == 'real' and not args.confirm_test_checkout:
        parser.error('Real mode requires a dedicated test checkout and reviewed storage paths; see docs/exp12.md')
    sys.exit(run_report(args.mode,args.label))
