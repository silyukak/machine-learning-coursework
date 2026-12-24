# Заметки по литературе

## Neural Ordinary Differential Equations

[Chen et al., 2018](https://arxiv.org/abs/1806.07366) — читал ранее. По методу сопряжённого состояния есть отдельный конспект.

Для курсовой важна возможность обучать правую часть ОДУ по дискретным наблюдениям траектории. Для этого можно интегрировать модель от начального состояния и сравнивать результат с наблюдениями в заданные моменты времени.

## Hamiltonian Neural Networks

[Greydanus, Dzamba, Yosinski, 2019](https://arxiv.org/abs/1906.01563) — прочитал статью.

В формуле (3) авторы сравнивают производные фазовых переменных с производными, полученными из обучаемого гамильтониана. Для Silverbox интересен переход от скалярного потенциала к силе через автоматическое дифференцирование.

## The Collective Dynamics of a Stochastic Port-Hamiltonian Self-Driven Agent Model in One Dimension

[Ehrhardt, Kruse, Tordeux, 2023](https://arxiv.org/abs/2303.14735v1) — частично разобрал раздел 2, в частности переход от уравнений движения (3) к матричной записи (5–7) при $\sigma=0$.

В переменных «расстояния между соседями и скорости» матрица $J$ задаёт консервативную часть динамики, а $R$ описывает потери энергии из-за различия скоростей соседей. Стохастическую часть пока не разбирал. Этот источник относится к первому этапу поиска задачи.

## Silverbox и идентификация систем

- [Wigren, Schoukens, 2013. Three free data sets for development and benchmarking in nonlinear system identification](https://www.nonlinearbenchmark.org/benchmarks/silverbox). Источник экспериментальной записи SNLS80mV, описания устройства и технической записки. V1 — вход, V2 — наблюдаемый выход. Для воспроизведения опубликованных чисел нужно сверять границы теста и окно инициализации.
- [Benchmarking for nonlinear system identification: Submission platform and baseline results](https://www.cambridge.org/core/journals/data-centric-engineering/article/benchmarking-for-nonlinear-system-identification-submission-platform-and-baseline-results/BD06B2C87096B4A700EE173A298A0FEC). Методика сопоставления моделей и роль эталонной реализации.
- [Desai et al. Port-Hamiltonian Neural Networks for Learning Explicit Time-Dependent Dynamical Systems](https://arxiv.org/abs/2107.08024). Архитектура для диссипации и внешнего воздействия. В нашем эксперименте вход измерен, а скорость предстоит оценивать.
- [Moradi et al., 2023. Output error port Hamiltonian neural networks: a Silverbox example](https://research.tue.nl/p/en/research-outputs/output-error-port-hamiltonian-neural-networks-a-silverbox-example). Одностраничные тезисы по применению pHNN к Silverbox. Для подробностей обучения по выходу полезен код OE-pHNN.

## Опорные репозитории GitHub

| Репозиторий | Что использовать или изучить |
|---|---|
| [MaartenSchoukens/nonlinear_benchmarks](https://github.com/MaartenSchoukens/nonlinear_benchmarks) | Прямая зависимость. Загрузчик Silverbox и RMSE. [Пример проверки](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/submission_examples/silverbox.py) задаёт порядок тестов, первые 50 отсчётов для инициализации и перевод в мВ. В соседнем simple_model.py стоит заглушка. |
| [greydanus/hamiltonian-nn](https://github.com/greydanus/hamiltonian-nn) | Оригинальный подход HNN, вычисление производных по состоянию. |
| [shaandesai1/PortHNN](https://github.com/shaandesai1/PortHNN) | Пример Дуффинга, интегратор и параметризация порт-гамильтоновой модели. |
| [sarvin90/OE-pHNN](https://github.com/sarvin90/OE-pHNN) | Обучение по ошибке выхода на двух массах и каскадных резервуарах. Отдельного ноутбука Silverbox в репозитории нет. |
| [GerbenBeintema/SS-encoder-WH-Silver](https://github.com/GerbenBeintema/SS-encoder-WH-Silver) | Пример оценки скрытого состояния на Silverbox. Перед сравнением проверить соответствие актуальному разбиению. |
| [MaartenSchoukens/deepSI](https://github.com/MaartenSchoukens/deepSI) | Подход SUBNET для обучения на фрагментах траекторий и инициализации состояния по истории наблюдений. |
| [MDCHAMP/nonlinear_baselines, снимок d9c4972](https://github.com/MDCHAMP/nonlinear_baselines/tree/d9c4972f6bd59cfdde23a014bc57579e2af957aa) | Код и численные результаты к таблице 6 статьи о платформе. Для Silverbox сверены разбиение из `dataload.py`, критерий из `src/metrics.py`, поиск параметров из `models.py` и `trainers.py`. Проект загружает только два файла прогнозов из `results/`. Независимая реализация в `src/silverbox/reference.py` использует NumPy и SciPy. |

Код моделей ARX и NARX в курсовой написан самостоятельно. Из внешних репозиториев для запуска нужны загрузчик и файлы эталонных прогнозов для сверки. Условия распространения кода и самих измерений следует проверять отдельно.

## Обучение по наблюдаемому выходу

Moradi et al., [Port-Hamiltonian Neural Networks with Output Error Noise Models](https://arxiv.org/abs/2502.14432) ([журнальная версия](https://www.sciencedirect.com/science/article/pii/S0005109826000762)). Для Silverbox особенно важны оценка состояния по истории, обучение на фрагментах и зависимость результата от интегратора. [Путеводитель по коду и вывод уравнений](docs/silverbox_math.md) объясняет, почему выход порта и напряжение датчика могут различаться.
