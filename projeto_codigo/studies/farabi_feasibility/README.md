# Estudo de viabilidade na base Farabi (dezembro de 2026)

Execução preliminar do Eixo 2 da IC2 (ResNet-50, EfficientNet-B0 e ViT-B/16 sob *transfer learning*)
na base hoje disponível, enquanto a coorte externa não chega. Não é a validação externa do Eixo 1, e
os números abaixo não são resultados científicos da IC2: todas as saídas levam
`evidence_level=preliminary_feasibility`.

## Leitura em uma frase

Nesta base, as três redes acertam de 79% a 82% das fotos, o mesmo nível de um modelo que não vê a
imagem e usa só a exposição da câmera (79,5%), e as predições acompanham o período em que a foto foi
tirada, não o diagnóstico.

## A base e por que ela só serve para viabilidade

Base completa de Moradi *et al.* (`Iridology_dataset.zip`, Hospital Farabi): 325 fotografias
originais de 3456 × 2304 pixels, uma pasta por pessoa e duas planilhas. É a origem do arquivo
histórico de faixas (`Data.zip`); o artigo associado foi retratado
(doi:10.1109/ICBME.2018.8703564).

| Requisito do contrato externo | Situação nesta base |
|---|---|
| Coorte independente da base histórica | Não: é a mesma origem |
| Identidade por pessoa | Sim: pasta por pessoa (191 pessoas no manifesto) |
| Rótulo clínico verificado | Não: vem da planilha dos autores; o critério dos controles não está documentado |
| Lateralidade por foto | Só quando a planilha indica um único olho; 251 de 323 fotos ficam como `U` |
| Aquisição comparável entre os grupos | Não: 90% das fotos DM2 aceitas são de maio a julho de 2016, e 88% das de controle, de agosto a novembro |

Uma pessoa com diabetes tipo 1 fica fora do manifesto.

## Como reproduzir

Os dados ficam fora do repositório. A partir de `projeto_codigo`, com a base extraída em `<base>`:

```powershell
python studies\farabi_feasibility\build_manifest.py `
  --photos-root <base>\raw `
  --control-sheet <base>\raw\Control_Iris.xlsx `
  --diabetic-sheet <base>\raw\Diabetic_Iris.xlsx `
  --output <saida>\manifest_farabi.csv

python -m iris_ic2 prepare-external --feasibility `
  --manifest <saida>\manifest_farabi.csv `
  --dataset-source "Iridology_dataset.zip (Moradi et al., Farabi Eye Hospital)" `
  --output <saida>\prepared

python studies\farabi_feasibility\audit_segmentation.py `
  --manifest <saida>\manifest_farabi.csv `
  --reference <geometria_de_referencia>.json `
  --skip-reference <fotos com referência descartada> `
  --output <saida>\segmentation_audit.json

python -m iris_ic2 deep --feasibility `
  --dataset <saida>\prepared\dataset.npz `
  --output <saida>\deep `
  --variants original brightness_low brightness_high contrast_low contrast_high `
  --seeds 42 123 2025 --folds 5 --epochs 10 --device cuda

python studies\farabi_feasibility\acquisition_controls.py `
  --prepared-manifest <saida>\prepared\manifest.csv `
  --predictions <saida>\deep\deep_predictions.csv `
  --fold-assignments <saida>\deep\deep_fold_assignments.csv `
  --case-months 2016-05 2016-06 2016-07 `
  --output <saida>\acquisition_controls.json
```

Execução registrada: Python 3.12.10, torch 2.14.1+cu130, torchvision 0.29.1+cu130, RTX 5090, cerca
de 19 minutos para as 225 avaliações. Fingerprint do conjunto preparado:
`b6552bda7a0d28aa2dee45928cda319ef566088684af9042b8916b2053b406aa`.

## Resultados

### 1. Segmentação

O segmentador havia sido testado só em olhos sintéticos. A auditoria compara os círculos de pupila
e íris com uma geometria de referência medida de forma independente (detector *starburst* com
RANSAC das respostas do PGC III, conferido visualmente), disponível para 319 das 323 fotos; as
outras quatro tiveram a referência descartada no próprio PGC III e entram em `--skip-reference`. Uma
foto concorda quando os erros de raio e de centro dos dois círculos ficam dentro de 10% do raio da
íris de referência.

| Medida | Segmentador anterior | Segmentador atual |
|---|---|---|
| Fotos aceitas pelos controles | 274 (166 controle, 108 DM2) | 239 (129 controle, 110 DM2) |
| Retenção por grupo | 94,9% controle e 73,0% DM2 | 73,7% controle e 74,3% DM2 |
| Fotos aceitas que concordam com a referência | 8,5% (23 de 270) | 97,1% (232 de 239) |
| Todas as fotos medidas que concordam | não disponível | 87,1% (278 de 319) |

Com o segmentador anterior, nove em cada dez faixas normalizadas não continham a íris correta, e a
exclusão dependia do grupo. O conjunto preparado tem 239 fotos de 149 pessoas (82 controles e 67
DM2). Das 84 fotos excluídas, 71 ficaram abaixo do contraste mínimo e 13 têm a íris cortada pela
borda da imagem.

### 2. Redes sob *transfer learning*

239 fotos, 149 pessoas, *folds* agrupados por pessoa, 5 *folds* × 3 sementes (15 avaliações por
modelo), pesos ImageNet, 10 épocas, lote 16, taxa 1e-4. Média ± desvio-padrão, condição original.

| Modelo | Acurácia | Sensibilidade | Especificidade | Precisão | F1 |
|---|---|---|---|---|---|
| ResNet-50 | 0,821 ± 0,064 | 0,818 ± 0,075 | 0,824 ± 0,101 | 0,808 ± 0,090 | 0,809 ± 0,064 |
| EfficientNet-B0 | 0,814 ± 0,032 | 0,800 ± 0,091 | 0,827 ± 0,068 | 0,803 ± 0,048 | 0,797 ± 0,040 |
| ViT-B/16 | 0,791 ± 0,045 | 0,788 ± 0,070 | 0,793 ± 0,058 | 0,767 ± 0,052 | 0,775 ± 0,052 |
| Só a exposição da câmera (sem imagem) | 0,795 ± 0,064 | 0,900 ± 0,083 | 0,706 ± 0,139 | 0,736 ± 0,092 | 0,804 ± 0,051 |

As variantes de brilho e contraste (±20%, aplicadas só no teste) mudam a acurácia em no máximo
0,01. A classe majoritária sozinha daria 0,54.

### 3. Controles de aquisição

A última linha da tabela acima é o primeiro controle: uma regressão logística que recebe apenas
log2(tempo de exposição × ISO) do EXIF, nos mesmos *folds*. As redes não se distinguem dela.

O segundo controle lê as predições das redes pelo período da foto. Os valores são a fração de
acertos, média das três sementes.

| Subgrupo | Fotos (pessoas) | ResNet-50 | EfficientNet-B0 | ViT-B/16 |
|---|---|---|---|---|
| Controles de agosto a novembro de 2016 | 114 (73) | 0,90 | 0,90 | 0,87 |
| Controles de maio a julho de 2016 | 15 (9) | 0,27 | 0,29 | 0,20 |
| DM2 de maio a julho de 2016 | 99 (61) | 0,89 | 0,88 | 0,84 |
| DM2 de agosto a novembro de 2016 | 11 (6) | 0,18 | 0,09 | 0,30 |

Quando o período e o diagnóstico discordam, as redes seguem o período: de 71% a 80% dos controles
fotografados nos meses dos casos são classificados como DM2, e de 70% a 91% dos casos fotografados
nos meses dos controles são classificados como controle. Esses dois subgrupos são pequenos (15 e 11
fotos).

O terceiro controle olha dentro das duas configurações de câmera com pelo menos 15 fotos de cada
grupo.

| Configuração | Fotos (controle, DM2) | Especificidade (ResNet, EfficientNet, ViT) | Sensibilidade (ResNet, EfficientNet, ViT) |
|---|---|---|---|
| ISO 800, 1/40 s | 20, 36 | 0,68; 0,75; 0,60 | 0,89; 0,87; 0,86 |
| ISO 800, 1/50 s | 18, 62 | 0,61; 0,63; 0,59 | 0,89; 0,88; 0,83 |

## O que dá e o que não dá para concluir

- O protocolo do Eixo 2 roda de ponta a ponta em fotografias reais, com *folds* por pessoa, e está
  pronto para ser repetido sem mudanças quando a coorte externa chegar.
- Nesta base, o desempenho das redes não pode ser atribuído à íris. Ele é o que se obtém sem olhar a
  imagem, e desaparece nos subgrupos em que a aquisição não acompanha o diagnóstico. Isso repete,
  com redes profundas, o viés de aquisição já descrito no PGC III.
- O estudo não mostra que a íris não carrega informação sobre DM2. Mostra que esta base não permite
  responder.
- Para a coorte nova: fotografar casos e controles no mesmo período e com a mesma configuração de
  câmera, registrar a lateralidade de cada foto e o critério de confirmação dos controles.

## Arquivos em `results/`

Somente números agregados. Manifesto, imagens e predições por amostra não entram no repositório.

| Arquivo | Conteúdo |
|---|---|
| `segmentation_audit.json` | Concordância do segmentador atual com a referência |
| `segmentation_audit_before.json` | A mesma auditoria com o código anterior (commit `8af8b5b`) |
| `deep_summary.csv` | Média e desvio-padrão por modelo e variante fotométrica |
| `acquisition_controls.json` | Os três controles de aquisição |

## Limites

- Uma única execução de 10 épocas por *fold*, sem busca de hiperparâmetros.
- O ViT-B/16 usa atenção não determinística em CUDA; repetir a execução pode alterar seus números
  na terceira casa decimal.
- Os limiares de qualidade da segmentação foram escolhidos com a mesma referência usada na
  auditoria.
- As métricas são por foto; 88 das 149 pessoas têm mais de uma foto no conjunto.
