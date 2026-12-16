#!/usr/bin/env python
# Compares site validation results (JUnit XML) between the base branch and a
# pull request, for workflow validate_detection_logic. Only per-site changes
# matter: many targets fail on CI runners regardless of the code (WAF, region).

import argparse
import sys
from pathlib import Path

from defusedxml import ElementTree as ET

CHECK_NAMES: dict[str, str] = {"test_false_pos": "F+", "test_false_neg": "F-"}
# A broken PR (import error, crashed workers) yields few or no testcases; an empty
# diff must not pass silently.
MIN_COVERAGE = 0.9


def load_results(xml_path: Path, include_skipped: bool = False) -> dict[tuple[str, str], bool]:
    """Map (site, check) to whether that check passed.

    Skipped checks are left out unless include_skipped (then they map to True);
    that form is only for counting which checks ran.
    """
    results: dict[tuple[str, str], bool] = {}
    for testcase in ET.parse(xml_path).getroot().iter("testcase"):
        test_name, _, site = testcase.get("name", "").partition("[")
        if test_name not in CHECK_NAMES or not site.endswith("]"):
            continue
        if testcase.find("skipped") is not None and not include_skipped:
            continue  # Inconclusive (WAF / flagged site): neither pass nor fail.
        passed = testcase.find("failure") is None and testcase.find("error") is None
        results[(site[:-1], CHECK_NAMES[test_name])] = passed
    return results


def diff_results(
    base: dict[tuple[str, str], bool], head: dict[tuple[str, str], bool]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (regressions, fixes) for checks present in both runs.

    An F- pass on base only means something if base's F+ also passed: a site
    that reports every username as claimed (e.g. a block page on the CI
    runner) passes F- trivially, so losing that pass is not a regression.
    """
    shared = sorted(base.keys() & head.keys())

    def meaningful(site: str, check: str) -> bool:
        return check != "F-" or base.get((site, "F+"), False)

    regressions = [key for key in shared if base[key] and not head[key] and meaningful(*key)]
    fixes = [key for key in shared if not base[key] and head[key]]
    return regressions, fixes


def render_summary(regressions: list[tuple[str, str]], fixes: list[tuple[str, str]]) -> str:
    lines = ["#### Detection logic validation (base vs. PR)\n"]
    if not regressions and not fixes:
        lines.append("No per-site changes detected.")
    if regressions:
        lines.append(f"**:x: {len(regressions)} regression(s)** (passed on base, fail on PR):\n")
        lines += ["| Target | Check |", "|---|---|"] + [f"| {s} | {c} |" for s, c in regressions]
    if fixes:
        lines.append(f"\n:heavy_check_mark: {len(fixes)} fix(es) (failed on base, pass on PR):\n")
        lines += ["| Target | Check |", "|---|---|"] + [f"| {s} | {c} |" for s, c in fixes]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare base vs. PR site validation results.")
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--retry", type=Path, help="Re-run of suspected regressions; overrides head results.")
    parser.add_argument("--base-retry", type=Path,
                        help="Re-run of the same suspects on base; overrides base results.")
    parser.add_argument("--regressed-out", type=Path, help="Write regressed site names (comma separated) here.")
    args = parser.parse_args()

    for path in (args.base, args.head, args.retry, args.base_retry):
        if path is not None and not path.is_file():
            print(f"Error: '{path}' does not exist.", file=sys.stderr)
            return 2

    base, head = load_results(args.base), load_results(args.head)
    # Coverage counts skipped checks: an inconclusive check still ran.
    ran = load_results(args.head, include_skipped=True)
    if not base or len(base.keys() & ran.keys()) < MIN_COVERAGE * len(base):
        print(f"Error: incomplete results (base {len(base)} checks, head {len(head)}); "
              "the PR run likely crashed. See the workflow logs.")
        return 2
    if args.retry is not None:
        head = {**head, **load_results(args.retry)}
    if args.base_retry is not None:
        base = {**base, **load_results(args.base_retry)}

    regressions, fixes = diff_results(base, head)
    if args.regressed_out is not None:
        args.regressed_out.write_text(",".join(sorted({site for site, _ in regressions})))

    print(render_summary(regressions, fixes))
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
