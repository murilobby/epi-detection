# Detecção de EPIs com rastreamento

[![CI](https://github.com/murilobby/epi-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/murilobby/epi-detection/actions/workflows/ci.yml)

[English version](README.en.md)

Sistema de visão computacional que detecta capacete e colete em trabalhadores, dá um ID a cada pessoa ao longo de um vídeo com ByteTrack e registra quem ficou sem cada EPI e por quanto tempo. Fiz o fine-tuning de um YOLOv8s no dataset público SH17, avaliei no conjunto de teste, analisei os erros e montei o rastreamento sobre o detector.

![Rastreamento no armazém](reports/track/warehouse_10817415/demo.gif)

A cor da caixa de cada pessoa indica o estado do capacete: verde para "sim", vermelho para "não" e cinza para "indefinido". As caixas finas brancas são os capacetes e coletes atribuídos a ela.

## Resultados em resumo

- **Detecção, no conjunto de teste:** mAP50 de 0,653 e mAP50-95 de 0,451. Por classe, o mAP50 foi de 0,864 para pessoa, 0,846 para cabeça, 0,483 para capacete e 0,422 para colete.
- **Dados:** a divisão oficial do SH17 vazava fotos da mesma sessão entre treino e validação em 92% das imagens de validação. Refiz a divisão agrupando por fotógrafo.
- **Erros:** o recall de capacete vai de 22% em objetos pequenos a 86% em grandes, e a revisão dos falsos positivos encontrou capacetes reais sem anotação no dataset.
- **Rastreamento:** IDs estáveis do começo ao fim no vídeo do armazém e nenhum alarme falso de capacete nos dois vídeos testados. O sistema só acusa a falta de um EPI quando a cabeça da pessoa é grande o bastante para o detector enxergá-lo.
- **Velocidade, numa RTX 3060 Ti:** a rede roda a cerca de 61 FPS e o pipeline completo, gravando o vídeo anotado, a 23–29 FPS em 1080p.
- **SAM 3:** gerei polígonos de segmentação das quatro classes a partir das caixas, por enquanto na validação. Sem nenhum treino, o SAM 3 chegou a AP50-95 de 0,605 em capacete e 0,596 em colete no teste, contra 0,303 e 0,244 do YOLOv8s ajustado, mas leva 1,6 s por imagem. Usado como revisor, encontrou capacetes e coletes reais sem anotação no SH17; no treino, revisei os 283 candidatos e corrigi 92 rótulos.

## Estrutura

```
configs/   configurações do dataset, do treino, do rastreamento e do ByteTrack, e a divisão usada
scripts/   um script por etapa, na ordem deste README
src/epi/   código usado pelos scripts: dados, avaliação, polígonos, rastreamento e gráficos
reports/   resultados versionados: análises, registro do treino, métricas, comparações e relatórios do rastreamento
slurm/     jobs para o cluster do NPAD
tests/     testes da atribuição de EPIs, do casamento por IoU, do mAP, dos polígonos, da divisão por fotógrafo e das correções de rótulos
```

Dados, pesos, vídeos e saídas de treino ficam em `data/`, `models/` e `runs/`, que não são versionados; os comandos abaixo recriam tudo. Os pesos treinados também estão disponíveis numa [Release](https://github.com/murilobby/epi-detection/releases/tag/pesos-v1).

## Ambiente

Python 3.11, PyTorch 2.14.1 com CUDA 12.6 e Ultralytics 8.4.171, rodando em uma RTX 3060 Ti (8 GB) no Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python scripts\check_gpu.py
```

As partes com o SAM 3 usam o transformers 5.27.0. O checkpoint `facebook/sam3` exige pedir acesso na [página do modelo](https://huggingface.co/facebook/sam3) no Hugging Face; com o acesso aprovado, rode `hf auth login` uma vez.

## Testes automatizados

Os testes em `tests/` cobrem partes da lógica que não depende do modelo: a atribuição de cabeça, capacete e colete a cada pessoa, a suavização do estado no tempo, o casamento de detecções por IoU usado na avaliação, o cálculo do mAP, a conversão de máscaras em polígonos, a divisão por fotógrafo e a aplicação das correções de rótulos. Rodam sem GPU e sem os pesos, e o GitHub Actions os executa a cada envio.

```powershell
pip install pytest==9.2.0
python -m pytest
```

## Teste rápido

Para rodar o sistema sem treinar, baixe os [pesos do treino](https://github.com/murilobby/epi-detection/releases/tag/pesos-v1) (22,5 MB) e use um vídeo seu ou o [vídeo do armazém](https://www.pexels.com/video/workers-with-safety-helmets-in-warehouse-10817415/), salvo em `data\videos\warehouse_10817415.mp4`:

```powershell
mkdir runs\train\yolov8s_640\weights, data\videos
curl.exe -L -o runs\train\yolov8s_640\weights\best.pt https://github.com/murilobby/epi-detection/releases/download/pesos-v1/best.pt
python scripts\track_video.py data\videos\warehouse_10817415.mp4 --report-dir runs\teste --video-out runs\teste\armazem.mp4
```

O vídeo anotado sai em `runs\teste\armazem.mp4`, e o relatório, na mesma pasta. Sem GPU NVIDIA, o script também roda na CPU, só que mais devagar.

**Licença dos pesos:** eles foram treinados com o SH17 e, por isso, seguem a licença CC BY-NC-SA 4.0 do dataset: uso não comercial, com atribuição e compartilhamento pela mesma licença. O código segue a AGPL-3.0 (veja [Licença](#licença)).

## Dados

Uso o [SH17](https://github.com/ahmadmughees/SH17dataset) (Ahmad e Rahimi, 2024, [doi:10.1016/j.jnlssr.2024.09.002](https://doi.org/10.1016/j.jnlssr.2024.09.002)), um dataset de EPIs voltado à indústria, com 8.099 imagens do Pexels e 17 classes, sob licença CC BY-NC-SA 4.0. As imagens não são redistribuídas neste repositório. Das 17 classes, uso quatro: `person`, `head`, `helmet` e `safety-vest`.

Para baixar e preparar (download de 13 GB; cerca de 29 GB em disco ao final):

```powershell
mkdir data\raw
curl.exe -L -C - -o data\raw\sh17.zip https://www.kaggle.com/api/v1/datasets/download/mugheesahmad/sh17-dataset-for-ppe-detection
python -m zipfile -e data\raw\sh17.zip data\raw\sh17
python scripts\prepare_sh17.py
python scripts\split_dataset.py
python scripts\find_near_duplicates.py
python scripts\analyze_dataset.py
```

Decisões sobre os dados:

- O download do Kaggle não inclui o arquivo com os nomes das classes. Converto a partir dos nomes nas anotações VOC, sem depender da ordem dos índices. Conferi que os índices YOLO batem com esses nomes em todas as caixas e com a ordem do `sh17.yaml` do repositório oficial.
- Na divisão oficial, 92% das imagens de validação são de fotógrafos que também aparecem no treino, e fotos de uma mesma sessão podem ser quase idênticas. Refiz a divisão em 70/15/15 agrupando por fotógrafo e equilibrando, entre os conjuntos, tanto o número de caixas quanto o número de imagens que contêm cada classe. Equilibrar só as caixas deixava a validação com 5 imagens de colete, uma delas com 50 coletes; agora são 32 na validação e 32 no teste. A divisão usada está em [configs/sh17_epi_split.csv](configs/sh17_epi_split.csv).
- Procurei quase-duplicatas com dHash. Nos pares que inspecionei, as duplicatas reais tinham distância de até 6 bits (de 64). Na minha divisão, os 2 pares nessa faixa que atravessam conjuntos são imagens diferentes; na oficial, 6 atravessam e todos são da mesma sessão de fotos. O dHash não detecta recortes nem imagens espelhadas. Os pares encontrados estão em [reports/near_duplicates.csv](reports/near_duplicates.csv).
- Reduzi as imagens para no máximo 1280 px no lado maior. As originais têm mediana de 23 megapixels, e decodificá-las a cada época deixaria o treino limitado pela CPU.

O que a análise mostrou ([reports/dataset](reports/dataset)):

- `person` tem 26 vezes mais caixas que `safety-vest`. Colete aparece em 213 imagens e capacete em 466.
- Com a imagem em 640 px, 53,6% dos capacetes têm menos de 32 px de lado, a faixa de objetos pequenos do COCO. Em 1280 px, são 35,9%.
- 88% dos capacetes e coletes têm pelo menos 90% da área dentro de uma caixa de pessoa, e 79% dos capacetes têm pelo menos metade da área dentro de uma caixa de cabeça. Ou seja, o SH17 costuma anotar a cabeça mesmo quando há capacete.
- Só 6,1% das cabeças têm um capacete sobreposto: boa parte das imagens não é de obra ou fábrica.
- No treino, 10 fotógrafos respondem por 53,5% das imagens.

![Tamanho das caixas em 640 px](reports/dataset/box_sizes_640.png)

## Treino

Fiz fine-tuning do YOLOv8s pré-treinado no COCO, com a configuração em [configs/train_yolov8s_640.yaml](configs/train_yolov8s_640.yaml):

```powershell
python scripts\download_weights.py
python scripts\train.py configs\train_yolov8s_640.yaml
python scripts\summarize_training.py
```

Escolhi o YOLOv8s em vez do YOLOv8n medindo os dois na minha GPU com [scripts/profile_models.py](scripts/profile_models.py) ([saída](reports/train/profile_models_rtx3060ti.txt)). O s tem 11,2 M de parâmetros e 28,6 GFLOPs, contra 3,2 M e 8,7 GFLOPs do n. Com batch 1, que é como o vídeo é processado, os dois levaram cerca de 8 ms por quadro, e esse tempo foi praticamente igual ao que a CPU gasta só para lançar os kernels na GPU. Com batch 32, em que a GPU fica de fato ocupada, o s custou 2,24 ms por imagem e o n, 1,14 ms. Ou seja, quadro a quadro, a capacidade extra do s sai quase de graça.

Decisões da configuração:

- Imagem de 640 px, batch 16 com acumulação de gradiente até um batch efetivo de 64.
- SGD com taxa de aprendizado inicial de 0,01, fixado em vez do modo automático, que escolhe o otimizador pelo número de iterações e mudaria conforme o batch.
- Até 100 épocas, com parada antecipada após 30 épocas sem melhora do mAP50-95 na validação.
- Semente 0 e modo determinístico: repetir o treino na mesma máquina dá o mesmo resultado.

Treinei na RTX 3060 Ti. O treino parou na época 78; a melhor época foi a 48, e levou 1,3 hora contando a validação de cada época. Na validação, o modelo da época 48 chegou a **mAP50 de 0,661 e mAP50-95 de 0,452**. O desempenho no conjunto de teste está na seção [Avaliação](#avaliação). O registro completo, com configuração, versões e commit usados, está em [reports/train/yolov8s_640](reports/train/yolov8s_640).

![mAP por época](reports/train/yolov8s_640/metrics.png)

Por volta da época 45, as perdas de validação de caixa e de distribuição param de cair enquanto as de treino continuam caindo: o modelo começa a se ajustar ao treino sem ganho em imagens novas, e a parada antecipada agiu nesse platô.

![Perdas por época](reports/train/yolov8s_640/losses.png)

## Avaliação

```powershell
python scripts\evaluate.py
python scripts\analyze_errors.py
```

Avaliei o modelo uma única vez no conjunto de teste, que não participou de nenhuma decisão. O limiar de confiança, 0,217, foi escolhido na validação, como o que maximiza o F1 médio das quatro classes. Resultados em [reports/eval/yolov8s_640](reports/eval/yolov8s_640):

| Classe | mAP50 | mAP50-95 | Precisão | Recall | F1 |
|---|---|---|---|---|---|
| person | 0,864 | 0,652 | 0,778 | 0,842 | 0,808 |
| head | 0,846 | 0,607 | 0,861 | 0,823 | 0,842 |
| helmet | 0,483 | 0,300 | 0,612 | 0,447 | 0,516 |
| safety-vest | 0,422 | 0,247 | 0,404 | 0,444 | 0,424 |
| **todas** | **0,653** | **0,451** | 0,664 (média) | 0,639 (média) | |

- O mAP50-95 no teste (0,451) ficou igual ao da validação (0,452): escolher o modelo pela validação não a superajustou.
- O mAP vem do Ultralytics. Precisão, recall e F1 eu calculei no pipeline de inferência, com uma classe por caixa, casando detecções e anotações por IoU >= 0,5 em ordem de confiança. Comparando os dois cálculos no conjunto de validação, no mesmo limiar, os meus números de capacete e colete ficaram abaixo dos do Ultralytics: a validação dele deixa uma mesma caixa ter várias classes (`multi_label=True`), o que explicou metade da diferença no recall de capacete. O restante eu não isolei.
- A matriz de confusão do Ultralytics usa confiança mínima de 0,001, que serve para o mAP mas não representa o uso real. Por isso calculei a minha no limiar de operação.

![Matriz de confusão](reports/eval/yolov8s_640/confusion_matrix.png)

O que os erros mostram:

- **O recall cai muito com o tamanho do objeto.** O recall de capacete é de 22% para objetos pequenos (menos de 32 px), 76% para médios e 86% para grandes, e 85 dos 141 capacetes do teste são pequenos. Todas as classes seguem o mesmo padrão, como a análise do dataset indicava.
- **O modelo quase não troca uma classe por outra; ele deixa de detectar.** Dos 78 capacetes perdidos, 69 não foram detectados como nada e 9 viraram cabeça. A contagem por classe e por causa está em [error_causes.csv](reports/eval/yolov8s_640/error_causes.csv).
- **Em 44 dos 78 capacetes perdidos (56%), o modelo detectou a cabeça no mesmo lugar**, mas não o capacete.
- **Revisei um por um os 40 falsos positivos de capacete** ([revisão](reports/eval/yolov8s_640/helmet_fp_review.csv), [todos os recortes](reports/eval/yolov8s_640/fp_helmet_all.jpg)): 22 são outros itens na cabeça (bonés, capuzes de macacão de proteção, máscaras contra poeira), 7 são erros de enquadramento sobre objetos anotados, 5 são fundo, 4 são capacetes reais sem anotação e 2 são ambíguos. Se esses 4 estivessem anotados, a precisão de capacete subiria de 0,612 para cerca de 0,650. É uma estimativa por inspeção visual, não uma medida.

![Recall por tamanho](reports/eval/yolov8s_640/recall_by_size.png)

Capacetes perdidos, dos maiores para os menores (verde: anotação; laranja: detecção):

![Capacetes perdidos](reports/eval/yolov8s_640/fn_helmet.jpg)

Falsos positivos de capacete de maior confiança:

![Falsos positivos de capacete](reports/eval/yolov8s_640/fp_helmet.jpg)

Os mesmos exemplos para colete: [perdidos](reports/eval/yolov8s_640/fn_safety-vest.jpg) e [falsos positivos](reports/eval/yolov8s_640/fp_safety-vest.jpg).

Os exemplos são recortes de imagens do SH17 (Pexels), sob CC BY-NC-SA 4.0.

## Rastreamento

Baixe os vídeos pelo navegador, nas páginas do [armazém](https://www.pexels.com/video/workers-with-safety-helmets-in-warehouse-10817415/) e da [obra](https://www.pexels.com/video/construction-workers-collaborating-on-site-30331740/) (o link direto com `curl` pode responder 403), e salve como `data\videos\warehouse_10817415.mp4` e `data\videos\site_30331740.mp4`. Depois:

```powershell
python scripts\evaluate.py --split val --out reports\eval\yolov8s_640_val
python scripts\calibrate_head_size.py
python scripts\track_video.py data\videos\warehouse_10817415.mp4
python scripts\track_video.py data\videos\site_30331740.mp4
python scripts\analyze_tracking.py reports\track\warehouse_10817415 reports\track\site_30331740
python scripts\snapshot.py runs\track\warehouse_10817415.mp4 reports\track\warehouse_10817415\snapshot.jpg --time-s 9
python scripts\make_gif.py runs\track\warehouse_10817415.mp4 reports\track\warehouse_10817415\demo.gif --start-s 6 --duration-s 4 --width 600
```

Em cada quadro, o detector encontra pessoas, cabeças, capacetes e coletes; o ByteTrack dá um ID a cada pessoa; e cada cabeça, capacete e colete é atribuído à pessoa que o contém, com as regras em [src/epi/track/ppe.py](src/epi/track/ppe.py). A configuração está em [configs/track.yaml](configs/track.yaml). O vídeo anotado vai para `runs/track/`, e o estado de cada pessoa em cada quadro, os trechos sem EPI e um resumo com tempos e FPS vão para [reports/track](reports/track).

Decisões:

- **Pessoas entram no ByteTrack a partir de confiança 0,1.** A segunda etapa de associação do ByteTrack usa detecções fracas para manter o ID de quem está parcialmente encoberto. Cabeça, capacete e colete usam o limiar de 0,217 escolhido na validação.
- **Usei os limiares do ByteTrack original** ([configs/bytetrack.yaml](configs/bytetrack.yaml)): um ID novo só nasce com confiança acima de 0,6. Com os 0,25 padrão do Ultralytics, detecções fracas de prateleiras viravam pessoas: o vídeo do armazém tinha 5 IDs para 2 pessoas.
- **O sistema só afirma que falta um EPI quando consegue enxergá-lo.** Se a cabeça da pessoa tem menos de 32 px na entrada do modelo, ou não foi detectada, o estado é "indefinido", e não "não". Calibrei esse limite na validação com [scripts/calibrate_head_size.py](scripts/calibrate_head_size.py): abaixo de 32 px, o recall de capacete fica em 32% ou menos; acima, entre 70% e 92% ([calibração](reports/track/head_size_calibration.csv)). Com 10 a 28 capacetes por faixa, a incerteza é grande: o intervalo de 95% do recall vai de 16% a 53% na faixa de 16 a 32 px e de 64% a 95% na de 32 a 48 px. Com faixas de 8 px, o limite saía 24 px, mas decidido por uma faixa com só 6 capacetes; usei faixas de 16 px, que dão a escolha mais conservadora.
- **O estado é suavizado no tempo:** só muda quando 70% das observações decisivas do último meio segundo concordam.

Testei em dois vídeos do Pexels, [um armazém](https://www.pexels.com/video/workers-with-safety-helmets-in-warehouse-10817415/) (1080p, 14 s, de Низам DRedd) e [uma obra](https://www.pexels.com/video/construction-workers-collaborating-on-site-30331740/) (4K, 7,8 s, de aksinfo7 universe). Vídeos públicos não têm anotação de rastreamento, então não calculei métricas como MOTA ou IDF1: conferi cada ID nos quadros anotados.

**Armazém** (GIF do topo): as duas pessoas mantiveram o mesmo ID nos 421 quadros. Ambas ficaram com capacete "sim" em 98,6% dos quadros (os primeiros 6 são o preenchimento da janela de suavização), sem nenhum alarme falso. O único evento registrado é verdadeiro: a pessoa de jaleco branco ficou 13,8 s sem colete. No estado bruto, o colete alternou 10 vezes entre "sim" e "não"; depois da suavização, nenhuma. Um ID extra durou 1 s sobre uma prateleira e ficou "indefinido", sem gerar evento.

![Quadro anotado do armazém](reports/track/warehouse_10817415/snapshot.jpg)

![Linha do tempo do armazém](reports/track/warehouse_10817415/timeline.png)

**Obra:** câmera parada, com seis pessoas rastreadas durante a maior parte do vídeo. O [resumo](reports/track/site_30331740/summary.json) registra 8 IDs: os das seis pessoas (1, 2, 3, 4, 5 e 11) e os IDs 12 e 14, que duram menos de 1 s cada (17 e 20 quadros). Conferindo os quadros, esses dois são detecções falsas de pessoa sobre o vão escuro de uma porta, no alto da imagem. Ficaram "indefinido", sem cabeça detectada, e não geraram evento.

- Os três trabalhadores de capacete à frente ficaram "sim" o tempo todo, e os dois sem colete tiveram o colete marcado como "não", corretamente.
- Um trabalhador ao fundo, de capacete e colete, tem cabeça de 7,7 px na entrada do modelo. Sem o limite de tamanho, ele gerava dois alarmes falsos; com o limite, fica "indefinido".
- **O custo:** o homem sentado, de boné, é uma violação real, mas a cabeça dele mede 27 px e também ficou "indefinido". Num vídeo 4K reduzido para 640 px, o sistema prefere não acusar a acusar sem conseguir ver. Rodar a inferência em resolução maior é o caminho para julgar essas pessoas.
- Um trabalhador de colete laranja, parcialmente atrás de outro, ficou com colete "não": o colete encoberto não foi detectado.

Os quadros anotados da obra não estão no repositório porque as pessoas são identificáveis, e a licença do Pexels não permite mostrá-las de forma negativa.

**Velocidade na RTX 3060 Ti**, em mediana por quadro ([resumo](reports/track/warehouse_10817415/summary.json)):

| Etapa | Armazém (1080p) | Obra (4K) |
|---|---|---|
| Ler o quadro | 2,5 ms | 9,7 ms |
| Rede, com pré-processamento e NMS | 16,3 ms (61 FPS) | 13,1 ms |
| Rastreamento e associação | 0,9 ms | 1,3 ms |
| Desenhar e gravar o vídeo | 15,4 ms | 46,7 ms |
| **Pipeline completo** | **34,2 ms (29 FPS)** | **71,2 ms (14 FPS)** |

Em 1080p, gravar o vídeo anotado custa quase tanto quanto a rede. As medidas variam entre execuções: em quatro execuções no armazém, a rede ficou entre 55 e 67 FPS e o pipeline entre 23 e 29 FPS.

## SAM 3: polígonos e comparação

O SH17 só tem caixas. Usei o [SAM 3](https://huggingface.co/facebook/sam3) (Meta, 2025) de duas formas: para gerar polígonos de segmentação das quatro classes a partir das caixas anotadas e, sem nenhum treino, como detector guiado por texto, para comparar com o YOLOv8s e revisar as anotações.

```powershell
python scripts\segment_sam3.py --splits val
python scripts\summarize_polygons.py
python scripts\review_polygons.py --split val
$w = "runs\train\yolov8s_640\weights\best.pt"
python scripts\zero_shot_sam3.py --split val
python scripts\compare_detectors.py --split val --yolo yolov8s_640=$w@640 yolov8s_640_inf960=$w@960 yolov8s_640_inf1280=$w@1280
python scripts\zero_shot_sam3.py --split test --chosen reports\compare\choices_from_val.json
python scripts\compare_detectors.py --split test --yolo yolov8s_640=$w@640 yolov8s_640_inf960=$w@960 yolov8s_640_inf1280=$w@1280
python scripts\audit_labels_sam3.py --split val
python scripts\zero_shot_sam3.py --split train --chosen reports\compare\choices_from_val.json --classes helmet safety-vest
python scripts\audit_labels_sam3.py --split train
python scripts\apply_label_fixes.py
```

### Polígonos a partir das caixas

O [scripts/segment_sam3.py](scripts/segment_sam3.py) passa ao SAM 3, no modo do SAM 2, a imagem e as caixas anotadas, e recebe uma máscara por caixa; a classe vem da anotação. Cada máscara vira um polígono no formato de segmentação do YOLO, num dataset novo (`data/processed/sh17_epi_seg`) com as mesmas imagens e a mesma divisão. Quando a máscara sai em vários pedaços, eles são unidos num polígono só, como o Ultralytics faz ao converter máscaras.

- **Cabeças.** A máscara padrão do modelo cobria só o cabelo em boa parte das cabeças: 33% delas ocupavam menos de metade da caixa. Comparei as três máscaras alternativas que o modelo oferece em 150 imagens da validação, e a segunda cobre rosto e cabelo; é a que uso para cabeças. Com ela, as cabeças que ocupam menos de metade da caixa caíram para 1,1%.
- **Recorte pela caixa.** Toda máscara é recortada pela caixa anotada, que delimita o objeto. A máscara das cabeças às vezes desce para o pescoço: em 33% delas, mais de 10% da máscara ficava fora da caixa.
- **Precisão numérica.** Rodo em float32. Em bfloat16 o SAM 3 ficava 2,7 vezes mais rápido, mas, num teste com 202 máscaras, 23 mudavam (IoU abaixo de 0,9 contra as de float32).

Sem máscaras de referência no SH17, a checagem automática compara cada máscara com a sua caixa ([reports/sam3/polygons](reports/sam3/polygons)). Na validação:

| Classe | Objetos | IoU entre a caixa da máscara e a anotada | IoU entre polígono e máscara | Em mais de um pedaço |
|---|---|---|---|---|
| person | 2.056 | 0,965 | 0,988 | 44,3% |
| head | 1.808 | 0,967 | 0,990 | 22,4% |
| helmet | 138 | 0,902 | 0,978 | 8,0% |
| safety-vest | 79 | 0,912 | 0,976 | 34,2% |

Os IoUs são medianas. Na revisão visual de 40 objetos sorteados por classe, ficaram corretos 38 capacetes, 37 cabeças, 34 pessoas e 32 coletes. Os erros mais comuns são pessoas partidas por grades ou por quem está na frente e coletes cobertos só em parte. Dois "coletes" eram botas, um erro de anotação que confirmei no XML original do SH17.

A geração levou 1,0 s por imagem (mediana) na RTX 3060 Ti, com pico de 3,4 GB de memória de vídeo. Por enquanto gerei só a validação; treino e teste somam cerca de 2 horas.

### SAM 3 sem treino contra o YOLOv8s

O [scripts/zero_shot_sam3.py](scripts/zero_shot_sam3.py) pede cada classe ao SAM 3 por texto. Testei dois ou três pedidos por classe ([configs/sam3_prompts.yaml](configs/sam3_prompts.yaml)) e escolhi na validação o de maior AP50-95: "person", "head", "helmet" e "reflective vest". Também na validação escolhi o limiar de confiança de cada detector, pelo maior F1 médio das detecções do `predict`, com uma classe por caixa, como o sistema as usa. Para o YOLOv8s, isso dá 0,27, e não o 0,217 da seção [Avaliação](#avaliação), escolhido na curva de F1 do Ultralytics; o F1 médio da validação difere só 0,006 entre os dois. Depois rodei o conjunto de teste uma vez, com essas escolhas.

O [scripts/compare_detectors.py](scripts/compare_detectors.py) mede todos os detectores com a mesma régua, que reproduz o mAP50-95 do Ultralytics (0,4520 contra 0,4513 no teste) e o da avaliação do COCO (0,4523); por classe, a diferença para o Ultralytics é de até 0,003. Os intervalos de 95% vêm de 1.000 sorteios de imagens com reposição, os mesmos para todos os detectores, o que torna pareada a diferença entre eles. Resultados em [reports/compare](reports/compare).

AP50-95 no conjunto de teste:

| Classe | YOLOv8s (640 px) | SAM 3 sem treino | Diferença |
|---|---|---|---|
| person | 0,653 (0,628–0,678) | 0,819 (0,802–0,836) | +0,165 (0,148 a 0,181) |
| head | 0,608 (0,578–0,637) | 0,498 (0,476–0,524) | −0,110 (−0,135 a −0,082) |
| helmet | 0,303 (0,222–0,395) | 0,605 (0,530–0,675) | +0,302 (0,230 a 0,371) |
| safety-vest | 0,244 (0,135–0,375) | 0,596 (0,456–0,708) | +0,353 (0,228 a 0,472) |
| **todas** | **0,452 (0,409–0,503)** | **0,630 (0,588–0,669)** | **+0,178 (0,136 a 0,218)** |

- **Sem treino, o SAM 3 supera o YOLOv8s ajustado em capacete, colete e pessoa,** e perde em cabeça. A maior diferença está nos objetos pequenos: no limiar de operação, ele encontra 84% dos capacetes pequenos do teste, contra 19% do YOLOv8s (22% no limiar 0,217).
- **Ele não substitui o detector do sistema.** O checkpoint do SAM 3 tem 860 M de parâmetros, contra 11,2 M do YOLOv8s, e levou 1,6 s por imagem (mediana) para as quatro classes na RTX 3060 Ti, contra 16 ms por quadro do YOLOv8s no vídeo.
- **Parte da vantagem vem da resolução.** O SAM 3 redimensiona a imagem para 1008 × 1008 px, e o YOLOv8s roda em 640 px. Rodar o mesmo modelo em 960 px, sem novo treino, subiu o AP50-95 de capacete de 0,303 para 0,350 (diferença de 0,004 a 0,084) e baixou o de pessoa de 0,653 para 0,572. Em 1280 px, o de pessoa caiu para 0,419. O modelo foi treinado em 640 px e perde objetos grandes quando os vê em escala maior; para ganhar nos pequenos sem perder nos grandes, a resolução maior precisa entrar no treino.
- **A régua precisa ordenar as detecções por confiança.** O casamento do Ultralytics supõe que as detecções chegam já ordenadas, como saem do NMS dele. As do SAM 3 não chegam assim, e sem a ordenação o mAP dele na validação caía para 0,09.

### Revisão das anotações com o SAM 3

O [scripts/audit_labels_sam3.py](scripts/audit_labels_sam3.py) lista dois tipos de suspeita para capacete e colete: detecções do SAM 3 com confiança de pelo menos 0,7 que não cobrem nenhuma anotação da classe (IoU abaixo de 0,3) e anotações que o SAM 3 não confirma, sem nenhuma detecção da classe com confiança de pelo menos 0,1 sobre elas. Os painéis ficam em `runs/sam3/audit`, fora do repositório, porque mostram pessoas identificáveis.

Na validação:

- **Objetos sem anotação:** 52 capacetes e 35 coletes. Dos 40 capacetes mais confiantes, 19 são capacetes reais, 5 são duvidosos e 16 não são capacetes de proteção (máscaras de solda, bonés, capuzes e capacetes de moto). Dos 35 coletes, 24 são coletes refletivos reais; 6 são jaquetas ou macacões refletivos, que o SH17 não deixa claro se contam como colete; 1 é duvidoso; e 4 não são colete (aventais, um colete acolchoado e um cinto de segurança). Nas imagens que conferi nos XML originais, as anotações faltam no próprio SH17, e não na minha conversão. Na imagem `pexels-photo-10202865`, por exemplo, há 7 capacetes anotados e nenhum dos 7 coletes visíveis.
- **Anotações sem confirmação:** 1 capacete, que o trabalhador segura no colo e o SAM 3 não viu, e 4 coletes: as duas botas citadas acima e dois coletes de 7 px, pequenos demais para o SAM 3.

Contando só os objetos reais que revisei, a validação teria 14% mais capacetes e 30% mais coletes se eles estivessem anotados. As detecções corretas sobre eles contam hoje como falsos positivos, para o YOLOv8s e para o SAM 3, e o treino provavelmente tem omissões parecidas, que ensinam o modelo a ignorar coletes reais.

No treino, rodei a mesma busca e revisei um por um os 283 candidatos, em recortes da foto original. Antes da revisão, um filtro descarta as detecções que coincidem com uma anotação de outra classe do SH17 (protetor facial, no caso do capacete; macacão de segurança ou roupa hospitalar, no do colete), o que tirou 37.

| Suspeita | Candidatos | Corrigidos | Sem mudança | Duvidosos |
|---|---:|---|---|---:|
| Capacete sem anotação | 127 | 37 acrescentados | 56 não são capacetes de proteção | 34 |
| Colete sem anotação | 90 | 52 acrescentados | 14 não são coletes refletivos | 24 |
| Capacete sem confirmação | 35 | 2 removidos | 30 corretos | 3 |
| Colete sem confirmação | 31 | 1 removido | 26 corretos | 4 |

Só corrigi os casos claros. Os duvidosos (borrados, escuros, cortados na borda e jaquetas refletivas de manga comprida, que o SH17 não deixa claro se contam como colete) ficaram como estavam. Os que não são EPI incluem chapéus, bonés, capacetes de moto, mochilas amarelas e coletes salva-vidas. As três remoções são dois giroflexes de máquina anotados como capacete e uma bota anotada como colete, erros que estão nos XML originais. As 92 correções, com a caixa e o motivo de cada uma, estão em [configs/label_fixes.csv](configs/label_fixes.csv), e os veredictos dos 283 candidatos em [reports/label_review/train_review.csv](reports/label_review/train_review.csv) (R real, N não é o EPI, D duvidoso, K anotação correta, X anotação errada).

O [scripts/apply_label_fixes.py](scripts/apply_label_fixes.py) gera `data/processed/sh17_epi_fixed`, com as mesmas imagens e os rótulos de 61 imagens do treino alterados. No treino, os capacetes passam de 648 para 683 (+5%) e os coletes de 370 para 421 (+14%), e as imagens com colete, de 149 para 177. Validação e teste continuam sem correção: corrigi-los com os candidatos do SAM 3 favoreceria o SAM 3 na comparação, e o retreino, com [configs/train_yolov8s_640_fixed.yaml](configs/train_yolov8s_640_fixed.yaml), precisa ser medido nos mesmos conjuntos de antes.

## Cluster

Também preparei o projeto para o supercomputador do NPAD/UFRN, com os jobs Slurm em [slurm/](slurm). O dataset gerado lá é idêntico byte a byte ao do meu PC, conferido com [scripts/dataset_fingerprint.py](scripts/dataset_fingerprint.py), que calcula um SHA-256 de cada parte.

```bash
python scripts/download_weights.py
mkdir -p logs
sbatch slurm/prepare_data.sh
sbatch slurm/train.sh configs/train_yolov8s_640.yaml
```

Os nós de cálculo não têm git, e os de CPU também não têm a `libGL` de que o OpenCV precisa; instalei os dois no ambiente conda, e os jobs carregam a `libGL` de lá. Os pesos e o dataset são baixados antes, no nó de login, para que os jobs não dependam de download.

Testei o treino numa GPU H200 pela fila de testes do cluster, mas a fila da partição tinha cerca de 27 jobs esperando. Como o treino na minha GPU levava 1h20, treinei localmente.

Agradeço ao Núcleo de Processamento de Alto Desempenho da UFRN (NPAD/UFRN) pelos recursos computacionais.

## Limitações

- **Domínio.** O SH17 é formado por fotos de banco de imagens, muitas fora de obras ou fábricas, em geral tiradas de perto. Uma câmera de segurança industrial, alta e distante, produziria mais objetos pequenos, justamente onde o modelo é mais fraco. Para usar o sistema num local real, seria preciso anotar imagens desse local e refazer o fine-tuning.
- **Capacete e colete têm poucos exemplos.** O teste tem 141 capacetes em 70 imagens e 81 coletes em 32 imagens, então as métricas dessas classes oscilariam com outra amostra: o intervalo de 95% do AP50-95 de colete vai de 0,135 a 0,375 (seção [SAM 3](#sam-3-polígonos-e-comparação)).
- **O rastreamento foi verificado só visualmente,** em dois vídeos curtos, sem métricas como MOTA e IDF1.
- **Pessoas pequenas ficam "indefinido",** como o homem de boné na obra. É a troca escolhida para não gerar alarmes falsos.
- **EPI encoberto conta como ausente** quando a cabeça da pessoa é visível, como no colete laranja da obra.
- **O "não" para colete é pouco confiável.** Na validação, entre as pessoas que o sistema julga (cabeça de 32 px ou mais), o detector achou 12 de 22 coletes anotados (55%) no limiar de 0,217: quase metade dos coletes passa despercebida e vira "não". Nem o tamanho da cabeça nem o da pessoa separa os casos confiáveis com esses poucos exemplos, então mantive a regra e registro a limitação.
- **O limiar de confiança maximiza o F1 médio,** que pesa falsos positivos e falsos negativos igualmente. Numa aplicação de segurança, deixar de ver uma violação pode custar mais que um alarme falso, e o limiar deveria ser escolhido com quem opera o sistema.
- **As anotações do SH17 têm erros.** Na validação, a revisão com o SAM 3 achou capacetes e coletes reais sem anotação que somam 14% e 30% dos anotados, então a precisão medida subestima a real. Corrigi só o treino, e só os casos claros; validação e teste ficaram como estavam, de propósito.
- **Os polígonos não têm referência.** O SH17 não tem máscaras, então a qualidade dos polígonos foi checada contra as caixas e por amostragem visual, não medida.

## Próximos passos

- Treinar em 1280 px, com a configuração em [configs/train_yolov8s_1280.yaml](configs/train_yolov8s_1280.yaml), para julgar pessoas pequenas como o homem de boné. Só aumentar a resolução na inferência melhora os objetos pequenos e piora os grandes (seção [SAM 3](#sam-3-polígonos-e-comparação)). Com 1280 px, o limite de 32 px de cabeça do rastreamento precisa ser recalibrado.
- Gerar os polígonos de treino e teste (`python scripts\segment_sam3.py --splits test train`, cerca de 2 horas) e treinar um YOLOv8s-seg.
- Retreinar com o treino corrigido ([configs/train_yolov8s_640_fixed.yaml](configs/train_yolov8s_640_fixed.yaml), cerca de 1h20) e comparar com o modelo atual na mesma validação e no mesmo teste.
- Exportar o modelo para ONNX e TensorRT e rodá-lo em C++ ou num dispositivo embarcado como um NVIDIA Jetson. O TensorRT funde camadas e executa a rede fora do Python, o que deve reduzir o custo de lançar kernels, que domina o tempo com batch 1.
- Gravar o vídeo anotado em paralelo ou com codificação por hardware, que hoje custa quase tanto quanto a rede.
- Anotar quadros de vídeos reais para medir MOTA e IDF1 e quantificar a queda de desempenho fora do SH17.

## Licença

O código está sob a AGPL-3.0, porque o projeto usa o Ultralytics YOLO, distribuído sob essa licença. Os pesos publicados na Release foram treinados com o SH17 e seguem também a licença CC BY-NC-SA 4.0 do dataset.

Os polígonos e a comparação da seção [SAM 3](#sam-3-polígonos-e-comparação) usam o SAM 3, da Meta, sob a [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE). Os pesos do SAM 3 não são redistribuídos aqui.
