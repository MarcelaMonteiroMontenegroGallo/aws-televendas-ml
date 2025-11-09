# Predição de Conversão em Televendas (AWS + SageMaker + Glue + TensorFlow/Scikit-Learn)

Repositório para o case do TCC/Pitch: prever a **probabilidade de conversão de ligações** em operações de televendas usando
**Regressão Logística**, **Perceptron** e **Deep Learning (Keras/TensorFlow)** no **Amazon SageMaker**, com dados preparados no **AWS Glue** e armazenados no **Amazon S3**.

> **Arquitetura**: S3 (raw) → Glue (ETL) → S3 (prepared) → SageMaker (training/hosting)  
> **Modelos**: Regressão Logística (baseline), Perceptron (1 camada), MLP (3 camadas)  
> **Métricas**: Accuracy, Recall e F1-Score (Scikit-Learn) / Accuracy e Val_Accuracy (TF)

## Estrutura
```
aws-televendas-ml/
├─ data/
│  └─ raw/telemarketing.csv            # Base sintética para testes
├─ glue/
│  └─ glue_job.py                      # Job Glue para limpeza/normalização e split train/test
├─ sagemaker/
│  ├─ scripts/
│  │  ├─ sklearn_train.py              # Regressão Logística (Scikit-Learn)
│  │  └─ tf_train.py                   # Perceptron/Deep (TensorFlow/Keras) - flag --model-type
│  └─ sagemaker_launcher.py            # Orquestra treinamento dos 3 modelos no SageMaker
├─ infra/
│  ├─ iam_sagemaker_execution_role.json# Política mínima exemplo
│  └─ iam_glue_job_role.json           # Política mínima exemplo
├─ requirements.txt
└─ README.md
```

## Passo a Passo (resumo)
1. **Gerar/usar dados**: este repo já inclui `data/raw/telemarketing.csv` (base sintética).  
2. **Criar bucket S3** e subir `data/raw/telemarketing.csv`.  
3. **Criar Job do Glue** usando `glue/glue_job.py` com parâmetros:  
   - `--SOURCE_S3=s3://<bucket>/raw/telemarketing.csv`  
   - `--TARGET_S3=s3://<bucket>/prepared/televendas/`
4. **Subir scripts de treino** (`sagemaker/scripts/*`) para `s3://<bucket>/code/`.
5. Rodar `sagemaker/sagemaker_launcher.py` (em Notebook do SageMaker ou local com boto3 credenciado):
   - Ajuste `role_arn`, `bucket`, `prefix_data`, `prefix_code`.
6. (Opcional) Fazer **deploy** do melhor modelo como endpoint.

### Observações
- Ajuste as **features** e `label_col` no Glue conforme seu CSV real.
- Escolha instâncias compatíveis com orçamento/tamanho do dataset (ex.: `ml.m5.large`).

## Licença
MIT
