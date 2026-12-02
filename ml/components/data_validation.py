from collections import Counter
from ml.entity.artifact_entity import DataValidationArtifact
from ml.utils.main_utils.utils import read_rows, save_json

class DataValidation:
    def __init__(self, data_ingestion_artifact, data_validation_config):
        self.artifact = data_ingestion_artifact
        self.config = data_validation_config

    def initiate_data_validation(self):
        report = {"valid": False, "errors": [], "warnings": []}
        try:
            train = read_rows(self.artifact.train_file_path)
            test = read_rows(self.artifact.test_file_path)
            if not train or not test:
                raise ValueError("Training and test splits must both be nonempty")
            for rows in (train, test):
                if any(not isinstance(r.get(k), str) or not r[k].strip() for r in rows for k in ("text", "category")):
                    raise ValueError("Null or blank text/category values are not allowed")
            counts = Counter(r["category"] for r in train)
            if len(counts) < 2 or min(counts.values()) < 20:
                raise ValueError("Need at least two classes and 20 training examples per class for stratified fit/validation/calibration/threshold splits")
            if set(r["category"] for r in test) - counts.keys():
                raise ValueError("Test split contains labels absent from training")
            seen = {}
            for row in train + test:
                key = " ".join(row["text"].lower().split())
                if key in seen and seen[key] != row["category"]:
                    raise ValueError("Identical normalized texts have conflicting categories")
                seen[key] = row["category"]
            normalize = lambda row: " ".join(row["text"].lower().split())
            overlap = len({normalize(r) for r in train} & {normalize(r) for r in test})
            if overlap:
                report["warnings"].append(f"Official splits contain {overlap} overlapping normalized texts; benchmark may be optimistic. Splits are preserved.")
            report.update(valid=True, train_rows=len(train), test_rows=len(test), class_counts=dict(counts), overlapping_texts=overlap)
        except (ValueError, OSError) as error:
            report["errors"].append(str(error))
            save_json(self.config.report_path, report)
            raise
        save_json(self.config.report_path, report)
        return DataValidationArtifact(self.artifact.train_file_path, self.artifact.test_file_path, self.config.report_path)
