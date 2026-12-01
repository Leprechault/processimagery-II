# Processamento Digital de Imagens II

**Instituto Federal de Educação, Ciência e Tecnologia de Mato Grosso (IFMT) - Campus Cáceres - Prof. Olegário Baldo**
Curso Técnico em Geoprocessamento - Modalidade EaD - Período letivo 2026/02 - Turma 2026/02 (2º semestre) - 68 h
**Docente: Prof. Alexandre dos Santos**

Repositório com os dados e os tutoriais em Python do componente curricular. Todos os dados são da região de **Cáceres (MT)**: a cidade, o rio Paraguai, o Pantanal, pastagens, cerrado e morros.

## Conteúdo programático e scripts

| Aula | Tópico | Script |
|---|---|---|
| 00 | Visualização no QGIS e captura de tela (print-screen); preparação do dataset | `tutorial/00_capturar_telas_qgis.py` (roda no QGIS) e `tutorial/00_preparar_dataset.py` |
| 01 | Fundamentos de Processamento Digital de Imagens | `tutorial/01_fundamentos.py` |
| 02 | Segmentação de Imagens | `tutorial/02_segmentacao.py` |
| 03 | Reconhecimento de Padrões | `tutorial/03_reconhecimento_padroes.py` |
| 04 | Aprendizado de Máquina Aplicado a Imagens | `tutorial/04_aprendizado_maquina.py` |
| 05 | Mineração de Dados e Seleção de Atributos | `tutorial/05_mineracao_selecao_atributos.py` |
| 06 | Classificação Orientada a Objetos e Rede Semântica | `tutorial/06_obia_rede_semantica.py` |
| 07 | Redes Neurais Artificiais e Deep Learning | `tutorial/07_redes_neurais.py` |
| 08 | Processamento de Imagens e Big Data | `tutorial/08_big_data.py` |
| 09 | Avaliação de Classificações e Modelos | `tutorial/09_avaliacao.py` |
| 10 | Aplicações Práticas | `tutorial/10_aplicacoes.py` |

O script `tutorial/00a_baixar_dados_reais_gee.py` documenta como os dados orbitais foram baixados do Google Earth Engine (uso do docente; os arquivos já estão no repositório).

## Dados

### Imagens de origem (`datasets/fonte`)

| Pasta | Sensor e conteúdo |
|---|---|
| `s2_blocos` | Sentinel-2 L2A de 19/07/2024 (0 % de nuvens), bandas B2, B3, B4, B8, B11 e B12, 10 m, 48 blocos de 512 x 512 pixels (40,96 km x 30,72 km, WGS 84 / UTM 21S) |
| `mapbiomas_blocos` | MapBiomas Coleção 10, ano 2024, nos mesmos blocos (referência) |
| `landsat` | Landsat 5 TM (estação seca de 2004) e Landsat 9 OLI-2 (estação seca de 2024), 30 m |
| `sentinel1` | Sentinel-1 GRD, VV e VH em dB x 100, cheia (março) e seca (julho) de 2024, 20 m |
| `nisar` | NISAR L2 GCOV, banda L, HH e HV em dB x 100, 22/08/2026 (seca) e 26/11/2026 (início das chuvas), 20 m |
| `s2_ndvi_mensal` | NDVI mensal (mediana) do Sentinel-2 em 2024, 12 bandas, 60 m |
| `s2_teca_serie` | NDVI do Sentinel-2 L2A em 67 datas (2016 a 2019) sobre talhões de teca da região, com máscara de nuvens (Cloud Score+) e máscara dos talhões, 10 m |
| `drone_parcelas` | Ortomosaico RGB (drone, 1 cm) das parcelas experimentais de forrageiras da escola: versão de 5 cm da área toda e recorte de 1 cm |
| `drone_pastagem_ifmt` | Voo do DJI Mavic 3M sobre a pastagem e a mata do campus (26/06/2025): 6 capturas RGB e bandas G, R, RE e NIR, com os parâmetros de calibração radiométrica |

### Dataset capturado da tela

| Pasta | Conteúdo |
|---|---|
| `tiles` | 48 recortes em cor verdadeira do Sentinel-2 mostrados no mapa do QGIS (512 x 512 pixels, 1 pixel da tela = 10 m) e capturados por print-screen |
| `mascaras` | Classe de referência de cada pixel (MapBiomas convertido para a legenda da disciplina) |
| `telas_qgis` | 12 capturas da janela inteira do QGIS com Sentinel-2 e MapBiomas no painel de camadas |
| `telas_drone` | Capturas do mapa do QGIS com o ortomosaico das parcelas e as fotos do drone |
| `telas_radar` | Capturas do mapa do QGIS com o NISAR em composição colorida |

Legenda: 1 Água, 2 Floresta, 3 Savana, 4 Campo natural (inclui campos alagáveis do Pantanal), 5 Pastagem, 6 Agricultura, 7 Urbano e não vegetado (ver `datasets/classes.csv`).

## Primeiros passos (para quem nunca usou Git)

O **Git** é um programa que baixa este repositório para o seu computador e, depois, atualiza os arquivos sempre que o professor publicar algo novo. O **GitHub** é o site onde o repositório fica guardado. Você não precisa criar conta no GitHub para baixar os dados.

### Passo 1. Instalar o Git

**Windows**

1. Acesse https://git-scm.com/downloads/win e clique em **Click here to download** (versão 64 bits).
2. Abra o arquivo baixado (`Git-....exe`) e clique em **Next** em todas as telas, mantendo as opções já marcadas, e por fim em **Install** e **Finish**.
3. Abra o **Prompt de Comando**: aperte a tecla Windows, digite `cmd` e tecle Enter.
4. Digite o comando abaixo e tecle Enter:

```
git --version
```

Se aparecer algo como `git version 2.xx.x.windows.1`, o Git está instalado. Se aparecer "não é reconhecido como um comando interno", feche o Prompt de Comando, abra de novo e repita; se continuar, reinicie o computador.

Alternativa no Windows 10 e 11: no Prompt de Comando, digite `winget install --id Git.Git -e --source winget`.

**Linux (Ubuntu, Mint, Debian)**: abra o Terminal e digite `sudo apt install git`.

**macOS**: abra o Terminal e digite `git --version`; se o Git não estiver instalado, o sistema oferece a instalação automaticamente.

### Passo 2. Instalar o Python

1. Acesse https://www.python.org/downloads/windows/ e baixe o instalador do Python 3.12 (**Windows installer (64-bit)**). As versões de 3.10 a 3.12 são as mais testadas com as bibliotecas da disciplina.
2. Na primeira tela do instalador, **marque a caixa "Add python.exe to PATH"** (passo importante) e clique em **Install Now**.
3. Alternativa no Windows 10 e 11: no Prompt de Comando, digite `winget install --id Python.Python.3.12 -e --source winget`.
4. Confira no Prompt de Comando (aberto de novo após a instalação):

```
python --version
```

O QGIS 3.22 LTR ou superior também é necessário para as etapas de visualização (https://qgis.org).

### Passo 3. Baixar o repositório (clonar)

Escolha uma pasta para guardar a disciplina, por exemplo `Documentos`. No Prompt de Comando:

```
cd %USERPROFILE%\Documents
git clone https://github.com/Leprechault/processimagery-II
```

O download tem cerca de 420 MB e pode levar alguns minutos. Ao final, existirá a pasta `Documentos\processimagery-II` com os dados e os scripts.

### Passo 4. Preparar o ambiente Python (só na primeira vez)

```
cd processimagery-II
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

O comando `activate` faz aparecer `(.venv)` no início da linha: isso indica que o ambiente da disciplina está ativo. No Linux e no macOS, use `source .venv/bin/activate` em vez de `.venv\Scripts\activate`.

### Passo 5. Executar um script

```
cd tutorial
python 01_fundamentos.py
```

Os resultados (figuras e tabelas) são gravados na pasta `resultados`.

### Nas próximas aulas: atualizar e voltar a trabalhar

Sempre que for estudar, abra o Prompt de Comando e digite:

```
cd %USERPROFILE%\Documents\processimagery-II
git pull
.venv\Scripts\activate
cd tutorial
```

O `git pull` baixa somente o que mudou desde a última vez. Se você alterou algum script e o `git pull` reclamar de "local changes", guarde suas alterações com `git stash`, rode `git pull` de novo e recupere-as com `git stash pop`. Para evitar esse problema, faça os exercícios numa cópia do script (por exemplo, `01_fundamentos_meu.py`).

### Sem Git (alternativa)

Se não conseguir instalar o Git, na página do repositório clique no botão verde **Code** e em **Download ZIP**, e depois extraia o arquivo (botão direito, **Extrair tudo**). Nesse caso, a cada atualização do professor será preciso baixar o ZIP inteiro de novo; por isso, o Git é o caminho recomendado.

Documentação oficial do Git em português: https://git-scm.com/book/pt-br/v2

## Uso dos scripts

Execute os scripts na ordem de 01 a 10 (os scripts 08, 09 e 10 usam o modelo salvo pelo 04). Para refazer as capturas de tela no QGIS (testado no QGIS 3.22.6 LTR):

```
"C:\Program Files\QGIS 3.22.6\bin\qgis-ltr.bat" --nologo --noplugins --code CAMINHO\tutorial\00_capturar_telas_qgis.py
python 00_preparar_dataset.py
```

O QGIS abre, captura os recortes e fecha sozinho (não mexa no mouse durante a execução).

## Fontes dos dados e referências

Sentinel-1 e Sentinel-2: Programa Copernicus (ESA/União Europeia). Landsat: USGS. NISAR: NASA/ISRO (JPL/ASF). Mapa de referência: Projeto MapBiomas, Coleção 10. Acesso aos dados orbitais: Google Earth Engine. Drone: IFMT Campus Cáceres. As referências completas, somente de universidades e de artigos científicos, estão em [REFERENCIAS.md](REFERENCIAS.md).
