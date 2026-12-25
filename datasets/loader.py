import csv
import json
from collections import defaultdict
from pathlib import Path

from config import FSDK_DIR, MAPP_DIR, OPP115_DIR, LEXGLUE_DIR
from logger import logger


class DatasetLoader:
    def __init__(self):
        self.datasets = {
            "OPP-115": OPP115_DIR,
            "LexGLUE": LEXGLUE_DIR,
            "FSDK": FSDK_DIR,
            "MAPP": MAPP_DIR
        }

    def load_all(self):
        examples = []

        logger.info(
            "Loading datasets",
            extra={
                "event": "dataset_loading_start",
                "data": {"datasets": list(self.datasets.keys())}
            }
        )

        for dataset_name, dataset_dir in self.datasets.items():
            dataset_dir = Path(dataset_dir)

            if not dataset_dir.exists():
                logger.warning(
                    f"Dataset directory not found: {dataset_dir}",
                    extra={
                        "event": "dataset_directory_missing",
                        "data": {"dataset": dataset_name}
                    }
                )
                continue

            if dataset_name == "OPP-115":
                dataset_examples = self._load_opp115(dataset_dir)
            elif dataset_name == "LexGLUE":
                dataset_examples = self._load_lexglue(dataset_dir)
            else:
                logger.info(
                    f"Skipping {dataset_name} until its schema is mapped",
                    extra={
                        "event": "dataset_skipped",
                        "data": {"dataset": dataset_name}
                    }
                )
                continue

            examples.extend(dataset_examples)

            logger.info(
                "Dataset loaded",
                extra={
                    "event": "dataset_loaded",
                    "data": {
                        "dataset": dataset_name,
                        "examples": len(dataset_examples)
                    }
                }
            )

        logger.info(
            "All datasets loaded",
            extra={
                "event": "dataset_loading_complete",
                "data": {"total_examples": len(examples)}
            }
        )

        return examples

    def _load_opp115(self, dataset_dir):
        annotations_dir = dataset_dir / "annotations"
        policies_dir = dataset_dir / "sanitized_policies"

        if not annotations_dir.exists() or not policies_dir.exists():
            logger.warning(
                "OPP-115 required directories are missing",
                extra={
                    "event": "opp115_directories_missing",
                    "data": {
                        "annotations": str(annotations_dir),
                        "policies": str(policies_dir)
                    }
                }
            )
            return []

        examples = []
        annotation_files = sorted(annotations_dir.glob("*.csv"))

        logger.info(
            "Loading OPP-115 annotations",
            extra={
                "event": "opp115_loading_start",
                "data": {"files": len(annotation_files)}
            }
        )

        for annotation_file in annotation_files:
            policy_file = self._find_policy_file(
                annotation_file,
                policies_dir
            )

            if policy_file is None:
                logger.warning(
                    "OPP-115 policy file not found",
                    extra={
                        "event": "opp115_policy_missing",
                        "data": {
                            "annotation_file": str(annotation_file)
                        }
                    }
                )
                continue

            segments = self._load_opp115_segments(policy_file)

            if not segments:
                continue

            segment_categories = defaultdict(set)

            try:
                with open(
                    annotation_file,
                    "r",
                    encoding="utf-8",
                    newline=""
                ) as f:
                    reader = csv.reader(f)

                    for row in reader:
                        if len(row) < 6:
                            continue

                        try:
                            segment_id = int(row[4])
                        except (ValueError, TypeError):
                            continue

                        category = row[5].strip()

                        if category:
                            segment_categories[segment_id].add(category)

            except Exception as exc:
                logger.exception(
                    "Failed to read OPP-115 annotation file",
                    extra={
                        "event": "opp115_annotation_error",
                        "data": {
                            "file": str(annotation_file),
                            "error": str(exc)
                        }
                    }
                )
                continue

            policy_examples = 0

            for segment_id, categories in segment_categories.items():
                if segment_id < 0 or segment_id >= len(segments):
                    continue

                text = self._clean_html(segments[segment_id])

                if not text:
                    continue

                categories = sorted(categories)

                examples.append({
                    "text": text,
                    "dataset": "OPP-115",
                    "dataset_categories": categories,
                    "source_file": policy_file.name,
                    "segment_id": segment_id
                })

                policy_examples += 1

            logger.info(
                "OPP-115 policy loaded",
                extra={
                    "event": "opp115_policy_loaded",
                    "data": {
                        "annotation_file": annotation_file.name,
                        "policy_file": policy_file.name,
                        "segments": len(segments),
                        "annotated_segments": len(segment_categories),
                        "examples": policy_examples
                    }
                }
            )

        logger.info(
            "OPP-115 loading complete",
            extra={
                "event": "opp115_loading_complete",
                "data": {"examples": len(examples)}
            }
        )

        return examples

    def _find_policy_file(self, annotation_file, policies_dir):
        prefix = annotation_file.name.split("_", 1)[0]
        candidates = sorted(policies_dir.glob(f"{prefix}_*.html"))
        return candidates[0] if candidates else None

    def _load_opp115_segments(self, policy_file):
        try:
            text = policy_file.read_text(
                encoding="utf-8",
                errors="replace"
            )
            return text.split("|||")
        except Exception as exc:
            logger.exception(
                "Failed to read OPP-115 policy",
                extra={
                    "event": "opp115_policy_read_error",
                    "data": {
                        "file": str(policy_file),
                        "error": str(exc)
                    }
                }
            )
            return []

    def _clean_html(self, text):
        replacements = {
            "<br>": " ",
            "<br/>": " ",
            "<br />": " "
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        return " ".join(text.split())

    def _load_lexglue(self, dataset_dir):
        examples = []
        csv_files = sorted(dataset_dir.glob("*.csv"))

        if not csv_files:
            logger.warning(
                "No CSV files found in LexGLUE directory",
                extra={
                    "event": "lexglue_csv_missing",
                    "data": {"directory": str(dataset_dir)}
                }
            )
            return examples

        for csv_file in csv_files:
            try:
                with open(
                    csv_file,
                    "r",
                    encoding="utf-8",
                    newline=""
                ) as f:
                    reader = csv.DictReader(f)

                    for row in reader:
                        text = row.get("clause_text", "").strip()
                        label = row.get("label_names", "").strip()

                        if not text or not label:
                            continue

                        is_unfair = row.get(
                            "is_unfair",
                            "0"
                        ).strip() == "1"

                        examples.append({
                            "text": text,
                            "dataset": "LexGLUE",
                            "dataset_label": label,
                            "fairness_label": label,
                            "is_unfair": is_unfair,
                            "source_file": csv_file.name,
                            "split": row.get("split", "")
                        })

            except Exception as exc:
                logger.exception(
                    "Failed to read LexGLUE file",
                    extra={
                        "event": "lexglue_file_error",
                        "data": {
                            "file": str(csv_file),
                            "error": str(exc)
                        }
                    }
                )

        logger.info(
            "LexGLUE loading complete",
            extra={
                "event": "lexglue_loaded",
                "data": {"examples": len(examples)}
            }
        )

        return examples


if __name__ == "__main__":
    loader = DatasetLoader()
    examples = loader.load_all()

    print(f"\nTotal normalized examples: {len(examples)}\n")

    for example in examples[:10]:
        print(json.dumps(
            example,
            indent=4,
            ensure_ascii=False
        ))