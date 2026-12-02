from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, Normalizer
from ml.entity.artifact_entity import DataTransformationArtifact
from ml.utils.main_utils.utils import read_rows, save_object


def feature_steps(name, seed=42):
    """Fresh unfitted transformers per trial; never fit vocabulary on held-out data."""
    steps = [("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=24000))]
    if name in ("XGBoost", "LightGBM"):
        steps += [("svd", TruncatedSVD(n_components=96, random_state=seed)), ("normalize", Normalizer())]
    return steps


class DataTransformation:
    def __init__(self, data_validation_artifact, data_transformation_config):
        self.artifact = data_validation_artifact
        self.config = data_transformation_config

    def initiate_data_transformation(self):
        train = read_rows(self.artifact.valid_train_file_path)
        test = read_rows(self.artifact.valid_test_file_path)
        texts = [r["text"] for r in train]
        labels = [r["category"] for r in train]
        encoder = LabelEncoder().fit(labels)
        seed = self.config.training_pipeline_config.seed
        xfit, xrest, yfit, yrest = train_test_split(texts, encoder.transform(labels), test_size=.3, stratify=labels, random_state=seed)
        xval, xcal, yval, ycal = train_test_split(xrest, yrest, test_size=.5, stratify=yrest, random_state=seed)
        data = dict(xfit=xfit, xval=xval, xcal=xcal, yfit=yfit, yval=yval, ycal=ycal,
                    xtest=[r["text"] for r in test], ytest=encoder.transform([r["category"] for r in test]))
        path = self.config.output_dir / "partitions.joblib"
        encoder_path = self.config.output_dir / "label_encoder.joblib"
        save_object(path, data)
        save_object(encoder_path, encoder)
        return DataTransformationArtifact(path, encoder_path)
