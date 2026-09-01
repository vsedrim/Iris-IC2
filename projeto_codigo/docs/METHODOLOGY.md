# Metodologia e rastreabilidade da IC2

Status: protocolo computacional implementado

Escopo: validação externa, descritores cromáticos, baseline clássico e transfer learning

## Rastreabilidade

| Requisito da IC2 | Implementação | Evidência produzida |
|---|---|---|
| Segundo dataset independente | `iris_ic2.preprocessing.prepare_external_manifest` | `dataset.npz`, `manifest.csv`, `metadata.json` e `exclusions.json` |
| Contrato completo do manifesto | `REQUIRED_MANIFEST_COLUMNS` | Validação de oito campos antes da leitura das imagens |
| Nome, hash e fonte do dataset | `dataset_name`, `dataset_sha256` e `dataset_source` | Metadados canônicos e configurações de execução |
| Identidade por pessoa | `person_id` e `require_evaluation_basis` | Bloqueio prévio e checagem de sobreposição em cada fold |
| Segmentação e normalização | `segment_iris` e `rubber_sheet_normalize` | Tensores RGB normalizados e relatório de exclusões |
| Baseline clássico | Grupo `classic` | Intensidades, LBP e Haralick com colunas nomeadas |
| Momentos HSV e LAB | Grupo `color` | Média, desvio padrão e assimetria por canal |
| Histogramas regionais HSV e LAB | Grupo `color` | Histogramas de 16 bins em quatro setores angulares |
| ResNet-50 | `build_deep_model("resnet50")` | Camada superior treinável e cabeça binária |
| EfficientNet-B0 | `build_deep_model("efficientnet_b0")` | Blocos superiores treináveis e cabeça binária |
| ViT-B/16 | `build_deep_model("vit_b_16")` | Dois blocos finais treináveis e cabeça binária |
| Inicialização ImageNet | `pretrained=True` por padrão | `deep_run_config.json` |
| Métricas | `classification_metrics` | Acurácia, sensibilidade, especificidade, precisão e F1 |
| Robustez fotométrica | Cinco variantes determinísticas | Variante em cada métrica e predição |

## Protocolo do dataset externo

O manifesto representa uma única coorte e exige:

1. nome estável do dataset;
2. identificador único por amostra;
3. caminho da imagem;
4. identificador real por participante;
5. rótulo binário DM2/controle;
6. lateralidade;
7. fonte clínica do rótulo;
8. estado de verificação do diagnóstico.

A preparação resolve caminhos relativos a partir da pasta do manifesto, calcula SHA-256 de cada imagem e do manifesto, e produz um fingerprint ordenado do dataset. O fingerprint combina nome da coorte, hash do manifesto, IDs, rótulos e hashes das imagens. A configuração de cada experimento também registra o SHA-256 do arquivo NPZ executado.

Todas as imagens de uma pessoa ficam no mesmo fold por `StratifiedGroupKFold`. O pipeline verifica programaticamente que os conjuntos de pessoas de treino e teste são disjuntos. Qualquer conflito de rótulo dentro de um mesmo `person_id` interrompe a preparação.

`evaluate` e `deep` exigem identidade proveniente do manifesto e todos os valores `diagnosis_verified=true`. O bloqueio ocorre antes do treinamento e não possui opção de bypass.

## Validade clínica das bases candidatas

CASIA-Iris, MMU e UBIRIS são conhecidas como bases biométricas de íris. A presença de imagens e IDs biométricos não implica a existência de diagnóstico de DM2. Este projeto não atribui rótulos clínicos a essas bases.

Uma coorte externa só pode testar a hipótese da IC2 quando contém:

- rótulos clínicos DM2/controle vinculados às imagens;
- IDs reais que permitam agrupar todas as imagens da mesma pessoa;
- origem clínica e estado de verificação dos rótulos;
- fonte, licença e condições de uso documentadas.

Sem esses elementos, os dados podem apoiar testes técnicos de segmentação, mas não uma avaliação de DM2.

## Protocolo de descritores

O grupo `classic` preserva a linha de base comparativa do projeto anterior. Ele contém pixels reamostrados, histograma LBP uniforme e propriedades de Haralick calculadas de GLCMs em múltiplas distâncias e ângulos.

O grupo `color` calcula, separadamente em HSV e LAB:

- média por canal;
- desvio padrão por canal;
- assimetria por canal;
- histogramas normalizados de 16 bins por canal em quatro setores angulares.

`FEATURE_GROUPS` é exatamente `("classic", "color")`. Os datasets preparados não armazenam vetores adicionais provenientes da segmentação. Essa fronteira mantém a IC2 separada do escopo médico do PGC.

## Protocolo de transfer learning

As três arquiteturas usam o catálogo TorchVision:

- ResNet-50 com `ResNet50_Weights.DEFAULT`;
- EfficientNet-B0 com `EfficientNet_B0_Weights.DEFAULT`;
- ViT-B/16 com `ViT_B_16_Weights.DEFAULT`.

O padrão congela as camadas inferiores, libera apenas os blocos superiores e substitui a cabeça por uma camada linear com duas saídas. O treinamento usa entropia cruzada ponderada por classe e AdamW. As imagens são redimensionadas para 224 por 224 e normalizadas com média e desvio padrão ImageNet.

`ColorJitter` é aplicado somente aos exemplos de treino da variante original. As variantes nomeadas de brilho e contraste são avaliadas somente no fold de teste. Sementes derivadas de modelo, fold e repetição estabilizam inicialização, embaralhamento e augmentação.

Os testes unitários constroem modelos com `pretrained=False`; nenhuma execução de teste baixa pesos.

## Legado

O comando `prepare` existe apenas para compatibilidade controlada com o arquivo histórico. A conversão usa um unpickler restrito a tipos NumPy, verifica limites do ZIP, repara a coluna angular vazia conhecida e remove duplicatas exatas.

A base histórica continha 196 linhas. A remoção de 73 duplicatas exatas reteve 123 imagens únicas. Os
IDs reais e o subtipo DM2 não podem ser verificados, e o nome `personBase` não demonstra agrupamento
por indivíduo. A acurácia antiga próxima de 0,92 e os *hotspots* locais permanecem achados históricos
a reavaliar.

A saída registra `provisional_only=true`, publicação retratada, IDs sintéticos e rótulos não
verificáveis. Ela pode ser inspecionada ou usada para testes de engenharia, mas não passa pelo gate de
avaliação e não fornece resultados científicos da IC2.

## Limites de interpretação

- O pipeline estima associações em coortes e não realiza diagnóstico individual.
- Desempenho interno não substitui validação externa.
- Variações de câmera, iluminação, população e protocolo podem causar domain shift.
- O status `diagnosis_verified` registra a verificação conduzida pelo projeto; o software não autentica prontuários.
- Segmentações sintaticamente válidas ainda exigem auditoria contra anotações representativas.
- Comparações entre modelos e grupos de descritores exigem plano estatístico e correção para múltiplas comparações.
