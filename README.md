# IC2

Este diretório é o repositório independente da segunda Iniciação Científica (IC2). O projeto contém
três eixos de contribuição:

1. avaliação em outro dataset independente;
2. ResNet-50, EfficientNet-B0 e Vision Transformers sob *transfer learning*;
3. momentos de cor e histogramas regionais nos espaços HSV e LAB.

O baseline clássico permanece como comparador. Morfologia da coroa, desvios circulares, sulcos e
colaretes pertencem ao PGC existente, mantido no repositório
[`vsedrim/Iris`](https://github.com/vsedrim/Iris).

## Conteúdo

- [projeto_IC_2026.tex](projeto_IC_2026.tex): proposta acadêmica da IC2.
- [projeto_codigo](projeto_codigo): pacote Python independente, testes e documentação metodológica.

O código executável usa o pacote `iris_ic2` e os comandos `prepare-external`, `extract`, `evaluate` e
`deep`. `FEATURE_GROUPS` contém somente `classic` e `color`. A avaliação é bloqueada quando a
identidade real por pessoa ou os rótulos clínicos verificados não estão disponíveis.

CASIA-Iris, MMU e UBIRIS não são apresentadas como bases com rótulos de DM2. Elas só podem cumprir o
primeiro eixo se houver rótulos clínicos vinculados às imagens e IDs reais dos participantes. Sem
esses elementos, servem apenas a testes técnicos.
