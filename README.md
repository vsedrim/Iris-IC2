# IC2

Este diretório é o repositório independente da segunda Iniciação Científica (IC2). O projeto contém
três eixos de contribuição:

1. avaliação em outro dataset independente;
2. ResNet-50, EfficientNet-B0 e Vision Transformers sob *transfer learning*;
3. momentos de cor e histogramas regionais nos espaços HSV e LAB.

O baseline clássico permanece como comparador. Morfologia da coroa, desvios circulares, sulcos e
colaretes pertencem ao PGC existente, mantido no repositório
[`vsedrim/Iris`](https://github.com/vsedrim/Iris).

## Andamento (dezembro de 2026)

Enquanto a coorte externa não chega, o Eixo 2 foi exercitado na base atual como estudo de
viabilidade, identificado como preliminar em todas as saídas. Não é a validação externa do Eixo 1.

- **Segmentação.** O segmentador só havia sido testado em olhos sintéticos. Contra uma geometria de
  referência, 8,5% das fotos que ele aceitava tinham os círculos corretos. Depois de refeito, são
  97,1% das 239 fotos aceitas, com a mesma retenção nos dois grupos.
- **Eixo 2.** ResNet-50, EfficientNet-B0 e ViT-B/16 ficam entre 0,79 e 0,82 de acurácia em 239 fotos
  de 149 pessoas, com divisão por pessoa.
- **Controles.** Um modelo que só recebe a exposição da câmera chega a 0,795, e as predições das
  redes acompanham o período da foto, não o diagnóstico. Nesta base, o desempenho não pode ser
  atribuído à íris.

Detalhes, tabelas e comandos em
[projeto_codigo/studies/farabi_feasibility](projeto_codigo/studies/farabi_feasibility) e na seção
"Andamento" de [projeto_IC_2026.pdf](projeto_IC_2026.pdf).

## Conteúdo

- [projeto_IC_2026.tex](projeto_IC_2026.tex): proposta acadêmica da IC2.
- [projeto_codigo](projeto_codigo): pacote Python independente, testes e documentação metodológica.

O código executável usa o pacote `iris_ic2` e os comandos `prepare-external`, `extract`, `evaluate` e
`deep`. `FEATURE_GROUPS` contém somente `classic` e `color`. A avaliação científica é bloqueada quando
a identidade real por pessoa ou os rótulos clínicos verificados não estão disponíveis; o modo de
viabilidade (`--feasibility`) permite exercitar o protocolo nesses casos e marca o resultado como
preliminar.

CASIA-Iris, MMU e UBIRIS não são apresentadas como bases com rótulos de DM2. Elas só podem cumprir o
primeiro eixo se houver rótulos clínicos vinculados às imagens e IDs reais dos participantes. Sem
esses elementos, servem apenas a testes técnicos.
