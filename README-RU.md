# VideoEmbedBench

Бенчмарк поиска видео и аудио по тексту с помощью Qwen3-VL-Embedding-2B, BidirLM-Omni-2.5B-Embedding и базовой связки R3D-18 + SentenceTransformer. Скачанные модели, медиафайлы и результаты хранятся локально и исключены из Git.

## Что будет подготовлено

- `dataset/msrvtt_100/` — 100 роликов из раздела MSR-VTT `test_1k`, длительностью от 15 до 30 секунд.
- `dataset/msrvtt_19/` — набор из 19 роликов, повторно использующий файлы из `msrvtt_100`.
- `dataset/audio_100/` — 100 аудиозаписей Clotho, каждая с пятью подписями.
- `models/Qwen3-VL-Embedding-2B/`, `models/BidirLM-Omni-2.5B-Embedding/` и `models/Cosmos-Embed1-448p-anomaly-detection/` — локальные копии моделей с Hugging Face.
- `results/` — JSON-файлы результатов, разложенные по наборам данных.

Страницы моделей: [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B), [BidirLM-Omni-2.5B-Embedding](https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding) и [Cosmos-Embed1-448p-anomaly-detection](https://huggingface.co/nvidia/Cosmos-Embed1-448p-anomaly-detection).

Подписи к MSR-VTT используются как текстовые запросы для поиска. Бенчмарк считает Recall@1, Recall@5 и MRR. Набор из 19 роликов подходит для быстрой проверки, а 100 роликов — для более крупного сравнения. Подготовки полного корпуса из 10 000 видео в проекте нет.

## Результаты бенчмарка: MSR-VTT (100 видео)

Чтобы проверить оригинальную [Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B), скачай её командой `python scripts/download_models.py --model qwen8b` и запусти:

```bash
python scripts/benchmark.py compare --dataset dataset/msrvtt_100/annotations.json --backend qwen8b --device cuda --output results/qwen8b_msrvtt_100.json
```

Оригинальные веса загружаются в FP16; слои распределяются между GPU, CPU и при необходимости диском. Обработка видео и перенос слоёв требуют дополнительной памяти и могут работать медленно.

Чтобы проверить [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) на том же наборе, скачай модель командой `python scripts/download_models.py --model embeddinggemma2`, затем запусти:

```bash
python scripts/benchmark.py compare --dataset dataset/msrvtt_100/annotations.json --backend embeddinggemma2 --device cuda --output results/embeddinggemma2_msrvtt_100.json
```

Модель работает в BF16 на поддерживаемых GPU, иначе в FP32. Для текстовых запросов используется префикс SearchQuery.

| Место | Модель | Recall@1 | Recall@5 | MRR |
| ---: | --- | ---: | ---: | ---: |
| 1 | Qwen3-VL-Embedding-8B (FP16) | 83% | 97% | 0.885 |
| 2 | EmbeddingGemma 2 | 81% | 93% | 0.869 |
| 3 | Qwen3-VL-Embedding-2B | 76% | 94% | 0.843 |
| 4 | Cosmos-Embed1-448p-anomaly-detection (FP16) | 75% | 92% | 0.828 |
| 5 | BidirLM Native (timestamps) | 71% | 91% | 0.800 |
| 6 | BidirLM Sampled Frames | 67% | 88% | 0.771 |
| 7 | R3D-18 + SentenceTransformer | 13% | 40% | 0.244 |

**Победитель:** Qwen3-VL-Embedding-8B. В этом запуске использовались 100 видео MSR-VTT длительностью 15–30 секунд.

## Запуск всего проекта через Docker

Установи Docker Engine с плагином Docker Compose. В корне проекта выполни:

```bash
cp .env.example .env
```

В Linux укажи в `.env` значения `HOST_UID` и `HOST_GID`, которые выводят команды `id -u` и `id -g`. Затем запусти:

```bash
docker compose -f docker/compose.yaml up --build
```

Compose последовательно запустит три этапа и будет показывать ход загрузки в терминале: скачает обе модели в `models/`, подготовит 100 видео MSR-VTT и набор из 19 видео на их основе, затем скачает и подготовит 100 аудиозаписей Clotho. После завершения подготовки запустится Streamlit. В логах появится ссылка **http://localhost:8501**. Открой её, выбери набор данных и подходящую модель, затем нажми **Run evaluation**.

Docker устанавливает Python-зависимости через [uv](https://docs.astral.sh/uv/) и сохраняет кэш пакетов между сборками. Если `requirements.txt` не менялся, Docker также повторно использует готовый слой с зависимостями.

При первом запуске скачиваются веса моделей и медиафайлы, поэтому подготовка может занять время. При следующих запусках уже готовые файлы используются повторно. Чтобы смотреть логи интерфейса в отдельном терминале, выполни `docker compose -f docker/compose.yaml logs -f app`. Для остановки нажми `Ctrl+C`.

Для инференса на видеокарте NVIDIA установи NVIDIA Container Toolkit и запусти:

```bash
docker compose -f docker/compose.yaml -f docker/compose.gpu.yaml up --build
```

Обычная конфигурация Docker работает и на CPU, но большие модели будут работать медленнее. Папки моделей и данных подключены с хоста, поэтому файлы останутся в проекте после остановки контейнеров.

## Запуск без Docker

Установи Python 3.12 и [uv](https://docs.astral.sh/uv/), затем создай виртуальное окружение:

```bash
uv venv venv --python 3.12
```

Активируй его в Bash:

```bash
source venv/bin/activate
```

Или в Fish:

```fish
source venv/bin/activate.fish
```

Установи зависимости Python:

```bash
uv pip install -r requirements.txt
```

Скачай веса моделей в папку `models/`. Hugging Face показывает прогресс передачи файлов и продолжает прерванную загрузку:

```bash
python scripts/download_models.py
```

Чтобы скачать только одну модель, добавь `--model qwen`, `--model bidirlm` или `--model cosmos`. Для обновления локальных весов добавь `--force`.

Подготовь все три набора данных: MSR-VTT на 100 роликов, его поднабор из 19 роликов и 100 аудиозаписей Clotho:

```bash
python scripts/prepare_all.py
```

Скрипт пропускает уже полностью подготовленные наборы. Добавь `--force`, чтобы подготовить их заново. Можно запускать подготовку по отдельности: `scripts/prepare_100_msrvtt.py`, `scripts/prepare_msrvtt_subset.py` или `scripts/prepare_100.py`.

Запусти интерфейс:

```bash
python scripts/run_streamlit.py
```

Открой <http://localhost:8501>. Выбери **MSR-VTT 19-video subset**, **MSR-VTT test 100 videos** или **Clotho audio test (100 clips)**. Для видео доступны Qwen, Cosmos Embed1, два режима BidirLM и R3D-18 + SentenceTransformer. Cosmos использует восемь кадров 448×448 и загружает веса в FP16 на CUDA. Для аудио доступна BidirLM audio ↔ text. Результаты сохраняются в `results/msrvtt_19/`, `results/msrvtt_100/` и `results/audio_100/`.

## Запуск бенчмарка из терминала

Например, сравнение видео-моделей на наборе из 100 клипов:

```bash
python scripts/benchmark.py compare \
  --dataset dataset/msrvtt_100/annotations.json \
  --backend all
```

Запуск только Cosmos на том же наборе из 100 видео MSR-VTT с CUDA/FP16:

```bash
python scripts/benchmark.py compare \
  --dataset dataset/msrvtt_100/annotations.json \
  --backend cosmos \
  --device cuda \
  --output results/cosmos_msrvtt_100.json
```

Сравнение `all` тоже включает Cosmos. Эта версия модели настроена на поиск аномалий, а тест здесь проводится на обычных видео MSR-VTT, поэтому результат будет сравнением между разными доменами.

Запуск аудиобенчмарка:

```bash
python scripts/benchmark_audio.py \
  --dataset dataset/audio_100/annotations.json
```

## Данные и лицензии

MSR-VTT загружается из [VLM2Vec/MSR-VTT](https://huggingface.co/datasets/VLM2Vec/MSR-VTT). Дополнительный аудиобенчмарк использует [Clotho](https://huggingface.co/datasets/gijs/clotho): аудиозаписи взяты с Freesound, а подписи распространяются на условиях [Clotho](https://zenodo.org/records/4783391). Перед передачей скачанных данных проверь условия исходного датасета. Не добавляй веса моделей, медиафайлы или результаты бенчмарка в Git.
