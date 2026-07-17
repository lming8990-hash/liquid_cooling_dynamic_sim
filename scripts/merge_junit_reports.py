"""Merge split pytest JUnit reports without losing individual test cases."""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def merge_reports(inputs: list[Path], output: Path) -> None:
    merged = ET.Element("testsuites", {"name": "pytest split full regression"})
    totals = {"tests": 0, "errors": 0, "failures": 0, "skipped": 0}
    total_time = 0.0

    for report in inputs:
        root = ET.parse(report).getroot()
        suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
        if not suites:
            raise ValueError(f"no testsuite found in {report}")
        for suite in suites:
            original_name = suite.get("name", "pytest")
            suite.set("name", f"{report.stem}:{original_name}")
            for key in totals:
                totals[key] += int(suite.get(key, "0"))
            total_time += float(suite.get("time", "0"))
            merged.append(suite)

    for key, value in totals.items():
        merged.set(key, str(value))
    merged.set("time", f"{total_time:.3f}")
    ET.indent(merged, space="  ")
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(merged).write(output, encoding="utf-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", "-o", required=True, type=Path)
    args = parser.parse_args()
    merge_reports(args.inputs, args.output)


if __name__ == "__main__":
    main()
