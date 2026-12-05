# Iris IC2

Pacote independente para validar, em uma segunda coorte, associações entre imagens de íris e rótulos clínicos de diabetes mellitus tipo 2 (DM2). O protocolo mede desempenho em nível de coorte. Ele não produz diagnóstico individual e não valida alegações iridológicas.

O PGC de vascularização, medidas oculares e morfologia está no repositório
[`vsedrim/Iris`](https://github.com/vsedrim/Iris). Esses eixos não fazem parte da API da IC2.

## Escopo implementado

- manifesto obrigatório para uma coorte externa independente;
- segmentação de pupila e íris em fotografias reais, auditada contra geometria de referência, seguida
  de normalização rubber sheet;
- baseline clássico com intensidades, LBP e Haralick;
- momentos de cor e histogramas por setor nos espaços HSV e LAB;
- validação cruzada estratificada e agrupada por pessoa;
- ResNet-50, EfficientNet-B0 e ViT-B/16 com pesos ImageNet por padrão;
- registro de nome, fingerprint SHA-256, fonte, manifesto, imagens e parâmetros do dataset;
- modo de viabilidade, identificado em todas as saídas, para coortes que não cumprem o contrato
  externo.

`FEATURE_GROUPS` contém somente `classic` e `color`. Famílias adicionais do PGC não fazem parte da API ou dos arquivos preparados pela IC2.

## Segmentação

A segmentação roda em uma cópia de trabalho com lado maior de 640 pixels e devolve os círculos nas
coordenadas da fotografia.

- **Limbo:** operador integro-diferencial nos dois arcos laterais (±40°), onde as pálpebras não
  cobrem a íris. A busca lê o mínimo entre os canais de cor, no qual a esclera é o único tecido
  claro, qualquer que seja a cor da íris.
- **Pupila:** borda circular mais interna dentro da íris. Uma pupila escura clareia para fora em
  todos os canais; uma pupila opaca (catarata) pode ser mais clara que uma íris castanha, mas é
  menos colorida, então o croma sobe para fora. A borda precisa existir em todos os setores do
  arco, e os reflexos da fonte de luz, com seu halo, não são lidos.
- **Controles de qualidade:** contraste mínimo nas duas bordas, anel com largura mínima e contornos
  dentro da imagem. As fotos rejeitadas ficam em `exclusions.json`, e os círculos das aceitas, em
  `segmentation.csv`.

`locate_iris` mede os círculos sem aplicar os controles; `segment_iris` mede e valida. O estudo em
[studies/farabi_feasibility](studies/farabi_feasibility) traz a auditoria em 323 fotografias.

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

A avaliação é bloqueada quando a identidade por pessoa não veio de um manifesto ou quando os rótulos clínicos não estão marcados como verificados. Nenhuma opção libera esses dados para a avaliação científica; a única execução permitida fora do contrato é o modo de viabilidade descrito abaixo, que carimba todas as saídas como preliminares.

CASIA-Iris, MMU e UBIRIS são bases biométricas de íris. Este projeto não afirma que elas forneçam rótulos de DM2. Um dataset externo só é válido para esta tarefa quando a coorte associada inclui rótulos clínicos DM2/controle e IDs reais por participante, além de fonte e licença documentadas.

## Modo de viabilidade

Serve para exercitar o protocolo em uma coorte que não cumpre o contrato externo, sem que o
resultado se confunda com a validação externa.

- `prepare-external --feasibility` aceita `eye=U` (lateralidade desconhecida) e marca o conjunto
  com `dataset_role=preliminary_feasibility` e `provisional_only=true`.
- `deep --feasibility` aceita rótulos não verificados, mas continua exigindo identidade por pessoa
  vinda do manifesto. Todas as linhas de métricas, predições e resumo saem com
  `evidence_level=preliminary_feasibility`.
- Sem `--feasibility`, `evaluate` e `deep` recusam um conjunto provisório, mesmo que os rótulos
  estejam marcados como verificados.

```powershell
.\.venv\Scripts\python.exe -m iris_ic2 prepare-external --feasibility `
  --manifest .\manifest.csv `
  --dataset-source "fonte da coorte" `
  --output .\data\feasibility

.\.venv\Scripts\python.exe -m iris_ic2 deep --feasibility `
  --dataset .\data\feasibility\dataset.npz `
  --output .\results\feasibility
```

O estudo de viabilidade na base atual (fotos originais da base Farabi) está em
[studies/farabi_feasibility](studies/farabi_feasibility).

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
| `segmentation.csv` | Círculos de pupila e íris e qualidade de cada imagem aceita |
| `features_<variant>.npz` | Matriz, nomes, grupos e variante dos descritores |
| `metrics_by_fold.csv` | Métricas clássicas por fold |
| `deep_metrics_by_fold.csv` | Métricas profundas por fold, com `evidence_level` em cada linha |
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
