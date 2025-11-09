import sagemaker
import boto3
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.tensorflow import TensorFlow

# ====== PARAMS ======
region        = boto3.Session().region_name
role_arn      = "arn:aws:iam::<SEU_ACCOUNT_ID>:role/<SageMakerExecutionRole>"
bucket        = "meu-bucket"
prefix_data   = "prepared/televendas"     # onde o Glue gravou train/ e test/
prefix_code   = "code"                    # onde você vai subir os scripts .py
label_col     = "converteu"

session = sagemaker.Session()

data_channels = {
    "train": f"s3://{bucket}/{prefix_data}/train/",
    "test":  f"s3://{bucket}/{prefix_data}/test/"
}

# 1) REGRESSÃO LOGÍSTICA
sk_est = SKLearn(
    entry_point="sklearn_train.py",
    role=role_arn,
    instance_type="ml.m5.xlarge",
    framework_version="1.2-1",
    py_version="py3",
    source_dir=f"s3://{bucket}/{prefix_code}",
    base_job_name="televendas-logreg",
    hyperparameters={"label-col": label_col}
)
sk_est.fit(inputs=data_channels, wait=True, logs=True)

# 2) PERCEPTRON (TensorFlow)
tf_perc = TensorFlow(
    entry_point="tf_train.py",
    role=role_arn,
    instance_type="ml.m5.xlarge",
    framework_version="2.14",
    py_version="py310",
    source_dir=f"s3://{bucket}/{prefix_code}",
    base_job_name="televendas-perceptron",
    hyperparameters={"label-col": label_col, "model-type": "perceptron", "epochs": 20, "batch-size": 64}
)
tf_perc.fit(inputs=data_channels, wait=True, logs=True)

# 3) DEEP (TensorFlow)
tf_deep = TensorFlow(
    entry_point="tf_train.py",
    role=role_arn,
    instance_type="ml.m5.xlarge",
    framework_version="2.14",
    py_version="py310",
    source_dir=f"s3://{bucket}/{prefix_code}",
    base_job_name="televendas-deep",
    hyperparameters={"label-col": label_col, "model-type": "deep", "epochs": 30, "batch-size": 64}
)
tf_deep.fit(inputs=data_channels, wait=True, logs=True)
