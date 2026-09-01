# Iris IC2

Pacote independente para validar, em uma segunda coorte, associações entre imagens de íris e rótulos clínicos de diabetes mellitus tipo 2 (DM2). O protocolo mede desempenho em nível de coorte. Ele não produz diagnóstico individual e não valida alegações iridológicas.

O PGC de vascularização, medidas oculares e morfologia está no repositório
[`vsedrim/Iris`](https://github.com/vsedrim/Iris). Esses eixos não fazem parte da API da IC2.

## Escopo implementado

- manifesto obrigatório para uma coorte externa independente;
- segmentação de pupila e íris seguida de normalização rubber sheet;
- baseline clássico com intensidades, LBP e Haralick;
- momentos de cor e histogramas por setor nos espaços HSV e LAB;
- validação cruzada estratificada e agrupada por pessoa;
- ResNet-50, EfficientNet-B0 e ViT-B/16 com pesos ImageNet por padrão;
- registro de nome, fingerprint SHA-256, fonte, manifesto, imagens e parâmetros do dataset.

`FEATURE_GROUPS` contém somente `classic` e `color`. Famílias adicionais do PGC não fazem parte da API ou dos arquivos preparados pela IC2.

## Requisitos de dados

O comando `prepare-external` exige estas colunas:

```csv
dataset_name,sample_id,image_path,person_id,label,eye,diagnosis_source,diagnosis_verified
coorte-clinica-2,sample-0001,images/person-001-left.jpg,person-001,0,L,clinical_record,true
coorte-clinica-2,sample-0002,images/person-002-left.jpg,person-002,1,L,clinical_record,true
```

Regras:

- `dataset_name` deve ser único dentro do manifesto;
- `sample_id` deve ser único;
- `person_id` deve ser um identificador real e estável do participante;
- `label` deve ser `0` para controle ou `1` para DM2;
- `eye` deve ser `L` ou `R`;
- `diagnosis_source` deve identificar a origem clínica do rótulo;
- `diagnosis_verified` deve registrar a verificação do rótulo.

A avaliação é bloqueada quando a identidade por pessoa não veio de um manifesto ou quando os rótulos clínicos não estão marcados como verificados. Não há flag de bypass.

CASIA-Iris, MMU e UBIRIS são bases biométricas de íris. Este projeto não afirma que elas forneçam rótulos de DM2. Um dataset externo só é válido para esta tarefa quando a coorte associada inclui rótulos clínicos DM2/controle e IDs reais por participante, além de fonte e licença documentadas.

## Instalação

Python 3.12 ou superior é necessário. A partir desta pasta:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,deep]"
```

Para executar apenas o pipeline clássico:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## Fluxo externo

Prepare uma coorte independente e registre sua fonte:

```powershell
.\.venv\Scripts\python.exe -m iris_ic2 prepare-external `
  --manifest .\external_manifest.csv `
  --dataset-source "DOI, URL ou identificador da coorte controlada" `
  --output .\data\external
```

Extraia baseline clássico e descritores cromáticos:

```powershell
.\.venv\Scripts\python.exe -m iris_ic2 extract `
  --dataset .\data\external\dataset.npz `
  --output .\data\external\features `
  --feature-groups classic color `
  --variants original brightness_low brightness_high contrast_low contrast_high
```

Avalie os classificadores clássicos:

```powershell
.\.venv\Scripts\python.exe -m iris_ic2 evaluate `
  --dataset .\data\external\dataset.npz `
  --features .\data\external\features `
  --output .\results\classical `
  --models logistic_regression svm random_forest mlp adaboost `
  --feature-sets all classic color classic+color `
  --variants original brightness_low brightness_high contrast_low contrast_high `
  --seeds 42 123 2025 `
  --folds 5
```

Execute transfer learning com as mesmas divisões por pessoa:

```powershell
.\.venv\Scripts\python.exe -m iris_ic2 deep `
  --dataset .\data\external\dataset.npz `
  --output .\results\deep `
  --models resnet50 efficientnet_b0 vit_b_16 `
  --variants original brightness_low brightness_high contrast_low contrast_high `
  --seeds 42 123 2025 `
  --folds 5 `
  --epochs 10 `
  --device auto
```

O TorchVision baixa pesos ImageNet na primeira execução real. `--no-pretrained` existe apenas para smoke tests e ablação.

## Legado provisório

`prepare` converte o arquivo legado revisado para NPZ sem permitir pickle durante os experimentos:

```powershell
.\.venv\Scripts\python.exe -m iris_ic2 prepare `
  --archive .\Data.zip `
  --layout personBase_invert `
  --output .\data\legacy `
  --acknowledge-unverified-legacy-metadata
```

A saída é marcada como provisória. IDs sintéticos de linha não comprovam identidade por pessoa, e o rótulo positivo não comprova subtipo DM2. Por isso, `evaluate` e `deep` recusam essa saída.

A base histórica continha 196 linhas. A deduplicação removeu 73 cópias exatas e reteve 123 imagens
únicas. O nome `personBase` não comprova que os grupos correspondam a pessoas reais. A acurácia antiga
próxima de 0,92 e os *hotspots* locais são achados históricos a reavaliar, não resultados da IC2.

## Saídas auditáveis

| Arquivo | Conteúdo |
|---|---|
| `dataset.npz` | Imagens normalizadas, rótulos, IDs e metadados canônicos |
| `manifest.csv` | Contrato por amostra e SHA-256 de cada imagem |
| `metadata.json` | Nome, fingerprint, fonte, hash do manifesto e limitações |
| `exclusions.json` | Imagens rejeitadas durante segmentação |
| `features_<variant>.npz` | Matriz, nomes, grupos e variante dos descritores |
| `metrics_by_fold.csv` | Métricas clássicas por fold |
| `deep_metrics_by_fold.csv` | Métricas profundas por fold |
| `*_predictions.csv` | Predições por amostra para auditoria |
| `*_fold_assignments.csv` | Alocação agrupada por pessoa |
| `run_config.json` e `deep_run_config.json` | Versões, hashes e parâmetros da execução |

## Testes

```powershell
$env:PYTHONPATH = "$PWD\src"
C:\src\Brazil\Iris-DM2\PGC\.venv\Scripts\python.exe -m pytest --color=no
```

Os testes deep constroem cada arquitetura com `pretrained=False`, portanto não baixam pesos.

Consulte [docs/METHODOLOGY.md](docs/METHODOLOGY.md) para rastreabilidade e limites científicos.
