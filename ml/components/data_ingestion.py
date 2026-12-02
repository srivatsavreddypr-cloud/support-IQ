import hashlib
import shutil
from ml.data import DATA, download
from ml.entity.artifact_entity import DataIngestionArtifact
from ml.utils.main_utils.utils import save_json

class DataIngestion:
    def __init__(self, data_ingestion_config):
        self.config = data_ingestion_config

    def initiate_data_ingestion(self):
        source = self.config.training_pipeline_config.data_dir
        if source.resolve() == DATA.resolve():
            download()
        output = self.config.output_dir
        output.mkdir(parents=True, exist_ok=True)
        manifest = {}
        for name in ("train.csv", "test.csv"):
            path = source / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset split: {path}")
            destination = output / name
            shutil.copyfile(path, destination)
            manifest[name] = {"source": str(path.resolve()), "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}
        provenance = output / "provenance.json"
        save_json(provenance, manifest)
        return DataIngestionArtifact(output / "train.csv", output / "test.csv", provenance)
