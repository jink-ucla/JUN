#!/usr/bin/env python3
"""Normalize external CXR benchmarks and build a leakage quarantine.

Raw-text manifests are prefixed ``private_`` (restricted: keep under $JUN_WORK/private). The quarantine
(quarantine.json: study/subject ids and text hashes) is restricted too: keep it under private/.
Defaults: --source-dir $JUN_WORK/private/benchmarks/source (the pinned RadEval Expert release is downloaded there),
--output-dir $JUN_WORK/private/benchmarks.
"""

from __future__ import annotations

import os
import sys
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[1:1] = [os.path.normpath(os.path.join(_HERE, os.pardir)), os.path.normpath(os.path.join(_HERE, os.pardir, 'src'))]
import _paths  # noqa: E402

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import urllib.request  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import pandas as pd  # noqa: E402

from report_norm import normalize_report, report_sha256  # noqa: E402


RADEXPERT_REPO = "IAMJB/RadEvalExpertDataset"
RADEXPERT_REVISION = "b4bd9d6ee75fcd155b6de466f1b7b7bd774408be"
RADEXPERT_FILENAME = "reader_study_final_with_annotationsv3.csv"
RADEXPERT_URL = (
    f"https://huggingface.co/datasets/{RADEXPERT_REPO}/resolve/"
    f"{RADEXPERT_REVISION}/{RADEXPERT_FILENAME}"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return normalize_report(str(value))


def normalize_study_id(value: Any) -> str:
    return re.sub(r"\D", "", str(value))


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def mimic_lookup(master_csv: Path) -> tuple[dict[str, str], dict[str, str]]:
    columns = ["study_id", "subject_id", "findings", "impression"]
    frame = pd.read_csv(master_csv, usecols=columns, dtype=str).drop_duplicates("study_id")
    subject_by_study: dict[str, str] = {}
    hash_by_study: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        study = normalize_study_id(row.study_id)
        subject_by_study[study] = normalize_study_id(row.subject_id)
        report = " ".join(part for part in (clean(row.findings), clean(row.impression)) if part)
        if report:
            hash_by_study[study] = report_sha256(report)
    return subject_by_study, hash_by_study


def build_rexval(
    reports_path: Path,
    errors_path: Path,
    subject_by_study: dict[str, str],
) -> list[dict[str, Any]]:
    reports = pd.read_csv(reports_path)
    errors = pd.read_csv(errors_path)
    output: list[dict[str, Any]] = []
    categories = sorted(errors["error_category"].unique().tolist())

    for study_number, report_row in reports.iterrows():
        reference = clean(report_row["gt_report"])
        study_id = normalize_study_id(report_row["study_id"])
        for candidate_type in ("radgraph", "bertscore", "s_emb", "bleu"):
            candidate = clean(report_row[candidate_type])
            labels = errors[
                (errors["study_number"] == study_number)
                & (errors["candidate_type"] == candidate_type)
            ].copy()
            per_rater = labels.groupby("rater_index")["num_errors"].sum()
            significant = labels[labels["clinically_significant"]].groupby("rater_index")[
                "num_errors"
            ].sum()
            insignificant = labels[~labels["clinically_significant"]].groupby(
                "rater_index"
            )["num_errors"].sum()
            by_category = {
                str(category): float(
                    labels[labels["error_category"] == category]
                    .groupby("rater_index")["num_errors"]
                    .sum()
                    .mean()
                )
                for category in categories
            }
            output.append(
                {
                    "dataset": "rexval",
                    "pair_id": f"rexval-{study_number:03d}-{candidate_type}",
                    "reference": reference,
                    "candidate": candidate,
                    "reference_sha256": report_sha256(reference),
                    "candidate_sha256": report_sha256(candidate),
                    "mimic_study_id": study_id,
                    "mimic_subject_id": subject_by_study.get(study_id),
                    "labels": {
                        "expert_mean_total": float(per_rater.mean()),
                        "expert_median_total": float(per_rater.median()),
                        "expert_mean_significant": float(significant.mean()),
                        "expert_mean_insignificant": float(insignificant.mean()),
                        "expert_mean_by_category": by_category,
                        "num_raters": int(per_rater.size),
                    },
                }
            )
    return output


def _numeric_sum(row: pd.Series, columns: list[str]) -> int:
    return int(pd.to_numeric(row[columns], errors="coerce").fillna(0).sum())


def build_radevalx(significant_path: Path, insignificant_path: Path) -> list[dict[str, Any]]:
    significant = pd.read_csv(significant_path)
    insignificant = pd.read_csv(insignificant_path)
    merged = significant.merge(
        insignificant,
        on=["report_id", "ground_truth", "M2Tr-Generation"],
        suffixes=("_significant", "_insignificant"),
        validate="one_to_one",
    )
    output: list[dict[str, Any]] = []
    sig_columns = [f"{index}_significant" for index in range(1, 9)]
    insig_columns = [f"{index}_insignificant" for index in range(1, 9)]
    for row_index, row in merged.iterrows():
        reference = clean(row["ground_truth"])
        candidate = clean(row["M2Tr-Generation"])
        output.append(
            {
                "dataset": "radevalx",
                "pair_id": f"radevalx-{int(row['report_id']):06d}",
                "reference": reference,
                "candidate": candidate,
                "reference_sha256": report_sha256(reference),
                "candidate_sha256": report_sha256(candidate),
                "mimic_study_id": None,
                "mimic_subject_id": None,
                "labels": {
                    "consensus_significant": _numeric_sum(row, sig_columns),
                    "consensus_insignificant": _numeric_sum(row, insig_columns),
                    "significant_by_category": [
                        int(0 if pd.isna(row[column]) else row[column])
                        for column in sig_columns
                    ],
                    "insignificant_by_category": [
                        int(0 if pd.isna(row[column]) else row[column])
                        for column in insig_columns
                    ],
                },
            }
        )
    return output


ANNOTATION_LINE = re.compile(r"^\s*\d+\.\s*([^:]+):\s*(\d+)\s*$")


def parse_radexpert_annotation(text: str) -> dict[str, Any]:
    section: str | None = None
    counts: dict[str, dict[str, int]] = {"significant": {}, "insignificant": {}}
    for line in str(text).splitlines():
        label = line.strip().rstrip(":").casefold()
        if label == "significant":
            section = "significant"
            continue
        if label == "insignificant":
            section = "insignificant"
            continue
        match = ANNOTATION_LINE.match(line)
        if match and section:
            counts[section][match.group(1).strip()] = int(match.group(2))
    if not counts["significant"] or not counts["insignificant"]:
        raise ValueError("could not parse RadEval Expert annotation")
    return {
        "significant": counts["significant"],
        "insignificant": counts["insignificant"],
        "significant_total": sum(counts["significant"].values()),
        "insignificant_total": sum(counts["insignificant"].values()),
    }


def ids_from_image_path(value: str) -> tuple[str | None, str | None]:
    # MIMIC-CXR paths contain both a two-digit shard (for example ``p13``)
    # and the actual subject directory (``pNNNNNNNN``).  Selecting the first
    # match silently quarantines the shard instead of the subject.  Use the
    # longest subject token and tolerate comma-separated multi-view paths.
    subjects = re.findall(r"(?:^|/)p(\d+)(?=/)", value)
    studies = re.findall(r"(?:^|/)s(\d+)(?=/)", value)
    subject = max(subjects, key=len) if subjects else None
    study = studies[0] if studies else None
    return subject, study


def build_radexpert(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    output: list[dict[str, Any]] = []
    for row_index, row in frame.iterrows():
        reference = clean(row["ground_truth"])
        subject_id, study_id = ids_from_image_path(str(row.get("images_path", "")))
        for prediction_index in (1, 2, 3):
            candidate = clean(row[f"prediction{prediction_index}"])
            output.append(
                {
                    "dataset": "radeval_expert",
                    "pair_id": f"radeval-expert-{row_index:03d}-p{prediction_index}",
                    "reference": reference,
                    "candidate": candidate,
                    "reference_sha256": report_sha256(reference),
                    "candidate_sha256": report_sha256(candidate),
                    "mimic_study_id": study_id,
                    "mimic_subject_id": subject_id,
                    "annotator": clean(row["annotator"]),
                    "annotation_type": clean(row["type"]),
                    "labels": parse_radexpert_annotation(row[f"annotation{prediction_index}"]),
                }
            )
    return output


def build_quarantine(datasets: list[list[dict[str, Any]]]) -> dict[str, Any]:
    report_hashes: set[str] = set()
    studies: set[str] = set()
    subjects: set[str] = set()
    source_counts: dict[str, int] = defaultdict(int)
    for records in datasets:
        for record in records:
            source_counts[record["dataset"]] += 1
            report_hashes.update((record["reference_sha256"], record["candidate_sha256"]))
            if record.get("mimic_study_id"):
                studies.add(record["mimic_study_id"])
            if record.get("mimic_subject_id"):
                subjects.add(record["mimic_subject_id"])
    return {
        "quarantine_version": "1.0.0",
        "normalization": "NFKC, whitespace collapse, punctuation-space removal",
        "source_pair_counts": dict(sorted(source_counts.items())),
        "report_sha256": sorted(report_hashes),
        "mimic_study_id": sorted(studies),
        "mimic_subject_id": sorted(subjects),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rexval-reports", type=Path, required=True)
    parser.add_argument("--rexval-errors", type=Path, required=True)
    parser.add_argument("--radevalx-significant", type=Path, required=True)
    parser.add_argument("--radevalx-insignificant", type=Path, required=True)
    parser.add_argument("--mimic-master", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=Path(_paths.WORK) / "private" / "benchmarks" / "source")
    parser.add_argument("--output-dir", type=Path, default=Path(_paths.WORK) / "private" / "benchmarks")
    args = parser.parse_args()
    os.umask(0o077)   # the manifests hold report text

    args.source_dir.mkdir(parents=True, exist_ok=True)
    radexpert_path = args.source_dir / RADEXPERT_FILENAME
    if not radexpert_path.exists():
        urllib.request.urlretrieve(RADEXPERT_URL, radexpert_path)

    subject_by_study, _ = mimic_lookup(args.mimic_master)
    rexval = build_rexval(args.rexval_reports, args.rexval_errors, subject_by_study)
    radevalx = build_radevalx(args.radevalx_significant, args.radevalx_insignificant)
    radexpert = build_radexpert(radexpert_path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "private_rexval.jsonl", rexval)
    write_jsonl(args.output_dir / "private_radevalx.jsonl", radevalx)
    write_jsonl(args.output_dir / "private_radeval_expert.jsonl", radexpert)
    quarantine = build_quarantine([rexval, radevalx, radexpert])
    (args.output_dir / "quarantine.json").write_text(
        json.dumps(quarantine, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    provenance = {
        "manifest_version": "1.0.0",
        "sources": {
            "rexval_reports": {"filename": args.rexval_reports.name, "sha256": file_sha256(args.rexval_reports)},
            "rexval_errors": {"filename": args.rexval_errors.name, "sha256": file_sha256(args.rexval_errors)},
            "radevalx_significant": {"filename": args.radevalx_significant.name, "sha256": file_sha256(args.radevalx_significant)},
            "radevalx_insignificant": {"filename": args.radevalx_insignificant.name, "sha256": file_sha256(args.radevalx_insignificant)},
            "radeval_expert": {
                "repository": RADEXPERT_REPO,
                "revision": RADEXPERT_REVISION,
                "url": RADEXPERT_URL,
                "sha256": file_sha256(radexpert_path),
            },
            "mimic_master": {"filename": args.mimic_master.name, "sha256": file_sha256(args.mimic_master)},
        },
        "pair_counts": {
            "rexval": len(rexval),
            "radevalx": len(radevalx),
            "radeval_expert": len(radexpert),
        },
        "quarantine_counts": {
            key: len(quarantine[key])
            for key in ("report_sha256", "mimic_study_id", "mimic_subject_id")
        },
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance["pair_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
