# Literature — проверенная база для статьи об оптимуме числа агентов

> **Назначение.** Расширенная проверенная база литературы к статье
> `article_tex/article.tex` (в самой статье используется `article_tex/references.bib`):
> прямые предшественники, теория ансамблей, выбор числа кластеров, метрики и
> статистика.
>
> **Дата проверки метаданных:** 13.12.2026.
> **Как проверялось:** DOI резолвился через Crossref, arXiv-препринты — через
> DataCite (`10.48550/arXiv.*`) и arXiv API; сверялись название, авторы, год,
> издание, том, страницы. Ни одна запись ниже не взята «по памяти» без проверки,
> кроме явно помеченных книг и трудов конференций без DOI.
>
> **Статусы:**
> ✅ — DOI/издание проверены, метаданные совпали;
> ⏳ — только препринт (arXiv), рецензируемая версия не подтверждена;
> ◻︎ — нет DOI (книга, труды конференции, технический отчёт), проверено по изданию.
>
> **Уровни:**
> ⭐ — ядро, цитировать обязательно;
> ○ — поддержка аргумента;
> · — контекст и «куда смотреть дальше».

---

## 0. Что говорит литература (сводка на одну страницу)

1. **Немонотонность — известный феномен, но в другой области.** В работах про
   LLM-агентов (2024–2026) качество растёт, затем падает с числом агентов:
   инвертированная U-кривая, оптимум зависит от силы модели и типа задачи
   [1, 2]. Механизм там — coordination overhead, а не размывание/фрагментация,
   поэтому результат переносится только как аналогия.
2. **Решает не число агентов, а корреляция их ошибок.** Классическая формула
   ρσ² + (1−ρ)σ²/K [11, 12] и её современное следствие: эффективное число
   независимых голосов ≤ 1/ρ [4, 21]. Это прямой фундамент §4.1 и §4.7.
3. **Разнообразие важнее количества.** Информационно-теоретические границы
   показывают, что выигрыш ограничен числом «эффективных каналов», а не K;
   два разнородных агента могут побить шестнадцать однородных [3, 5].
4. **«Много — не всегда лучше» — не маргинальное мнение.** Отбор членов
   ансамбля и прунинг описаны давно [17], а степенные законы убывания ошибки
   от размера ансамбля [20] дают количественную форму насыщения Q(K).
5. **Выбор числа кластеров — отдельная задача с другим критерием.** Силуэт,
   gap, BIC/ICL, стабильность [29–36] оптимизируют структуру связей, а не
   качество обнаружения при бюджете тревог; расхождение K_c и K* ожидаемо.
6. **Оценка TSAD — методологически спорная область.** Point-adjust и
   стандартные бенчмарки критикуются [55–58]; событийные метрики [54] и
   EVT-порогование [60] нужно указывать явно.

**Главный вывод для позиционирования:** прямых работ «оптимум числа агентов
при фиксированном бюджете параметров в reconstruction-based TSAD» нет.
Ближайшие — LLM-MAS (феноменология) и MoE (бюджет и гранулярность). Наш вклад —
перенос вопроса в TSAD и разделение «оптимум механизма» vs «угадывание K_c».

---

## 1. Прямые предшественники: сколько агентов/моделей нужно ⭐

**[1] ⭐ Kim, Y., Gu, K., Park, C. и др. (2025).** Towards a Science of Scaling
Agent Systems. arXiv:2512.08296. ⏳
→ Систематически варьируют число агентов и стратегии координации. Отдача
немонотонна, оптимум зависит от ёмкости базовой модели и типа координации;
при высокой точности одиночного агента координация может давать отрицательный
эффект. Ближайшая по духу работа к нашей постановке, но про LLM и без бюджета
параметров.

**[2] ⭐ Li, J., Gu, Z., Cai, Y., Feng, H. (2026).** Scaling Behavior of Single
LLM-Driven Multi-Agent Systems. arXiv:2606.00655. ⏳
→ Фреймворк SIMAS: инвертированная U-кривая качества по числу однородных
агентов; оптимум зависит от силы модели (в обзорах сообщается о 2–4 агентах),
после оптимума растёт coordination overhead. Прямой аналог нашей немонотонности
Q(K), но природа агентов другая — переносить только как аналогию.

**[3] ⭐ Yang, Y., Qu, C., Wen, M., Shi, L. и др. (2026).** Understanding Agent
Scaling in LLM-Based Multi-Agent Systems via Diversity. arXiv:2602.03794. ⏳
→ Информационно-теоретическая рамка: качество ограничено не числом агентов, а
числом эффективных информационных каналов; разнородные агенты превосходят
однородные при меньшем K. Идейно совпадает с нашим N_eff и тезисом
«выигрыш даёт декорреляция, а не количество».

**[4] ⭐ Morante, S., García-Rubio, M. R. (2026).** Correlation limits the
reliability of ensemble decision making with large language models. Discover
Informatics, 1(1), art. 35. https://doi.org/10.1007/s44564-026-00040-z ✅
→ Эффективное число независимых голосов ограничено сверху 1/ρ: сто агентов при
ρ = 0.3 эквивалентны примерно трём. Даёт моментную оценку ρ с бутстрэп-
интервалами и чек-лист отчётности. Прямая поддержка §4.1 и §4.7; стоит
позаимствовать саму формулу эффективного размера и способ оценки ρ.

**[5] ○ Turkmen, Y., Buyukates, B., Bastopcu, M. (2026).** Don't Always Pick the
Highest-Performing Model: An Information Theoretic View of LLM Ensemble
Selection. arXiv:2602.08003. ⏳
→ При равной попарной корреляции ошибка ансамбля сходится к ненулевому полу;
предложен жадный отбор по взаимной информации. Полезно для §4.5–4.6 и для
будущего weighted aggregator.

**[6] ○ Li, J., Zhang, Q., Yu, Y., Fu, Q., Ye, D. (2024).** More Agents Is All
You Need. arXiv:2402.05120. ⏳
→ Простейшее масштабирование: несколько экземпляров одной LLM + голосование;
качество растёт с числом «агентов», но с насыщением; авторы сообщают, что эффект
сильнее на сложных задачах. Хороший контраст: без декорреляции рост K даёт
ограниченный выигрыш.

**[7] ○ Chen, L., Davis, J. Q., Hanin, B., Bailis, P., Stoica, I., Zaharia, M.,
Zou, J. (2024).** Are More LLM Calls All You Need? Towards Scaling Laws of
Compound Inference Systems. arXiv:2403.02419. ⏳
→ Эмпирические scaling laws для compound-систем: качество как функция числа
вызовов/агентов предсказуемо, показатель зависит от задачи, больше вызовов не
всегда лучше. Методологически близко к нашей идее искать K* по кривой Q(K).

**[8] ○ Qian, C., Xie, Z., Wang, Y., Liu, W. и др. (2024).** Scaling Large
Language Model-based Multi-Agent Collaboration. arXiv:2406.07155. ⏳
→ MACNET: масштабирование коллаборации до тысяч агентов и «collaborative
scaling law» с выходом на насыщение. Полезно как пример насыщающейся кривой
K → качество.

**[9] ○ Cemri, M., Pan, M. Z., Yang, S., Agrawal, L. A. и др. (2025).** Why Do
Multi-Agent LLM Systems Fail? arXiv:2503.13657. ⏳
→ Таксономия отказов MAS (MAST): рассогласование агентов, сбои верификации,
проблемы координации. Даёт язык для «фрагментации свидетельств» (§4.4) и для
раздела ограничений.

---

## 2. Теория ансамблей: корреляция ошибок, разнообразие, размер

**[10] ⭐ Breiman, L. (1996).** Bagging predictors. Machine Learning, 24(2),
123–140. https://doi.org/10.1007/BF00058655 ✅
→ Усреднение снижает дисперсию, но корреляция базовых моделей ограничивает
выигрыш. Базовая ссылка для §4.1.

**[11] ⭐ Ueda, N., Nakano, R. (1996).** Generalization error of ensemble
estimators. Proceedings of ICNN'96, vol. 1, 90–95.
https://doi.org/10.1109/ICNN.1996.548872 ✅
→ Формула ошибки ансамбля ρσ² + (1−ρ)σ²/K: именно её использует §4.1.
Обязательная ссылка, в статье она уже фигурирует.

**[12] ⭐ Krogh, A., Vedelsby, P. (1995).** Neural network ensembles, cross
validation, and active learning. Advances in Neural Information Processing
Systems 7, 231–238. MIT Press. ◻︎
→ Разложение неоднозначности: ошибка ансамбля = средняя ошибка − разнообразие.
Даёт второе (не корреляционное) объяснение, почему декорреляция полезна.

**[13] ○ Hansen, L. K., Salamon, P. (1990).** Neural network ensembles. IEEE
Transactions on Pattern Analysis and Machine Intelligence, 12(10), 993–1001.
https://doi.org/10.1109/34.58871 ✅
→ Классика ансамблей: усреднение и голосование как способ снизить разброс.
Историческая опора для §4.1.

**[14] ○ Dietterich, T. G. (2000).** Ensemble methods in machine learning.
Multiple Classifier Systems (MCS 2000), LNCS 1857, 1–15.
https://doi.org/10.1007/3-540-45014-9_1 ✅
→ Три причины эффективности ансамблей: статистическая, вычислительная,
репрезентационная. Полезно, чтобы не сводить всё к одной формуле.

**[15] ○ Brown, G., Wyatt, J., Harris, R., Yao, X. (2005).** Diversity creation
methods: a survey and categorisation. Information Fusion, 6(1), 5–20.
https://doi.org/10.1016/S1566-2535(04)00037-5 ✅
→ Таксономия способов создавать разнообразие. Декорреляция — управляемый
ресурс, а не побочный эффект; опора для выбора группировки каналов.

**[16] ○ Kuncheva, L. I., Whitaker, C. J. (2003).** Measures of diversity in
classifier ensembles and their relationship with the ensemble accuracy. Machine
Learning, 51(2), 181–207. https://doi.org/10.1023/A:1022859003006 ✅
→ Обзор мер разнообразия и предупреждение: «разнообразие» не однозначно и
слабо связано с приростом. Пригодится, если будем измерять декорреляцию агентов.

**[17] ⭐ Zhou, Z.-H., Wu, J., Tang, W. (2002).** Ensembling neural networks:
Many could be better than all. Artificial Intelligence, 137(1–2), 239–263.
https://doi.org/10.1016/S0004-3702(02)00190-X ✅
→ Большой ансамбль не всегда лучше: отбор членов важен. Прямой аргумент против
«больше агентов = лучше» и в пользу внутреннего оптимума.

**[18] ○ Lakshminarayanan, B., Pritzel, A., Blundell, C. (2017).** Simple and
scalable predictive uncertainty estimation using deep ensembles. Advances in
Neural Information Processing Systems 30. arXiv:1612.01474. ⏳
→ Deep ensembles: практическая база ансамблевого скоринга и калибровки
неопределённости; полезно для §4.5.

**[19] ○ Fort, S., Hu, H., Lakshminarayanan, B. (2019).** Deep ensembles: A loss
landscape perspective. arXiv:1912.02757. ⏳
→ Почему deep ensembles работают: разнообразие найденных решений, а не только
усреднение. Поддерживает тезис «важна декорреляция, а не число».

**[20] ⭐ Lobacheva, E., Chirkova, N., Kodryan, M., Vetrov, D. (2020).** On
power laws in deep ensembles. Advances in Neural Information Processing
Systems 33. arXiv:2007.08483. ⏳
→ NLL ансамбля убывает по степенному закону от размера: даёт количественную
форму насыщения и способ оценить предельный выигрыш. Полезно для §4.6 и для
описания Q(K) без квадратичной подгонки.

**[21] ○ Kish, L. (1965).** Survey Sampling. Wiley. ◻︎
→ Источник формулы эффективного размера выборки N_eff = 1/Σw_k². Именно её
использует §4.7; корректно ссылаться на Киша, а не изобретать обозначение.

---

## 3. Смеси экспертов: бюджет, гранулярность, число экспертов

**[22] ⭐ Jacobs, R. A., Jordan, M. I., Nowlan, S. J., Hinton, G. E. (1991).**
Adaptive mixtures of local experts. Neural Computation, 3(1), 79–87.
https://doi.org/10.1162/neco.1991.3.1.79 ✅
→ Смесь локальных экспертов с гейтом: прототип идеи «свой эксперт на свою
подзадачу». Концептуальный предок «агент на группу каналов».

**[23] ○ Jordan, M. I., Jacobs, R. A. (1994).** Hierarchical mixtures of experts
and the EM algorithm. Neural Computation, 6(2), 181–214.
https://doi.org/10.1162/neco.1994.6.2.181 ✅
→ Иерархические смеси экспертов и EM. Полезно, если обсуждать иерархическую
группировку каналов.

**[24] ○ Shazeer, N., Mirhoseini, A., Maziarz, K. и др. (2017).** Outrageously
large neural networks: The sparsely-gated mixture-of-experts layer. ICLR 2017.
arXiv:1701.06538. ⏳
→ Условные вычисления при фиксированном бюджете: растёт число экспертов, а не
стоимость. Прямая аналогия «бюджет делится на K агентов».

**[25] ○ Fedus, W., Zoph, B., Shazeer, N. (2022).** Switch Transformers: Scaling
to trillion parameter models with simple and efficient sparsity. Journal of
Machine Learning Research, 23(120), 1–39. arXiv:2101.03961. ⏳
→ Масштабирование числа экспертов при фиксированных FLOPs; инженерные
ограничения на рост K.

**[26] ⭐ Krajewski, J., Ludziejewski, J., Adamczewski, K., Pióro, M. и др.
(2024).** Scaling laws for fine-grained mixture of experts. arXiv:2402.07871. ⏳
→ Scaling laws с гранулярностью: при фиксированном бюджете есть оптимальный
размер эксперта. Ближайшая формальная аналогия нашей задачи «как поделить B
между K агентами» (§4.2).

**[27] ○ He, X. O. (2024).** Mixture of a million experts. arXiv:2407.04153. ⏳
→ Предел дробления: очень много мелких экспертов. Полезно как граница режима
K → ∞ и как аргумент, что «мельче» не значит «лучше».

**[28] ○ Masoudnia, S., Ebrahimpour, R. (2014).** Mixture of experts: a
literature survey. Artificial Intelligence Review, 42(2), 275–293.
https://doi.org/10.1007/s10462-012-9338-y ✅
→ Обзор MoE: гейтинг, обучение, применимость. Для related work одним абзацем.

---

## 4. Выбор числа кластеров и группировка каналов

**[29] ⭐ Rousseeuw, P. J. (1987).** Silhouettes: a graphical aid to the
interpretation and validation of cluster analysis. Journal of Computational and
Applied Mathematics, 20, 53–65.
https://doi.org/10.1016/0377-0427(87)90125-7 ✅
→ Силуэт: компактность и разделённость. Оптимизирует геометрию, а не качество
обнаружения — основа §6.2.

**[30] ⭐ Tibshirani, R., Walther, G., Hastie, T. (2001).** Estimating the number
of clusters in a data set via the gap statistic. Journal of the Royal
Statistical Society: Series B, 63(2), 411–423.
https://doi.org/10.1111/1467-9868.00293 ✅
→ Gap-статистика: сравнение с равномерным нулевым распределением. Оценивает K_c,
не K*.

**[31] ○ Schwarz, G. (1978).** Estimating the dimension of a model. The Annals
of Statistics, 6(2), 461–464. https://doi.org/10.1214/aos/1176344136 ✅
→ BIC: правдоподобие со штрафом за сложность. Нужна вероятностная модель;
у нас детерминированный автоэнкодер, поэтому применимо ограниченно.

**[32] ○ Biernacki, C., Celeux, G., Govaert, G. (2000).** Assessing a mixture
model for clustering with the integrated completed likelihood. IEEE
Transactions on Pattern Analysis and Machine Intelligence, 22(7), 719–725.
https://doi.org/10.1109/34.865189 ✅
→ ICL: выбор числа компонент смеси с учётом разделимости. Тот же аргумент, что
и для BIC: критерий другой задачи.

**[33] ○ Ben-Hur, A., Elisseeff, A., Guyon, I. (2002).** A stability based
method for discovering structure in clustered data. Pacific Symposium on
Biocomputing 7, 6–17. https://doi.org/10.1142/9789812799623_0002 ✅
→ Устойчивость кластеризации при подвыборках. Измеряет воспроизводимость, а не
качество детекции; полезно для отбора устойчивого K_c.

**[34] ○ Milligan, G. W., Cooper, M. C. (1985).** An examination of procedures
for determining the number of clusters in a data set. Psychometrika, 50(2),
159–179. https://doi.org/10.1007/BF02294245 ✅
→ Сравнение десятков процедур выбора K: критерии систематически расходятся.
Сильный аргумент, что «один индекс» не решает нашу задачу.

**[35] ○ Sugar, C. A., James, G. M. (2003).** Finding the number of clusters in
a dataset: An information-theoretic approach. Journal of the American
Statistical Association, 98(463), 750–763.
https://doi.org/10.1198/016214503000000666 ✅
→ Информационно-теоретический скачок: альтернатива gap-статистике с явной
моделью. Для обзора критериев K_c.

**[36] ○ Caliński, T., Harabasz, J. (1974).** A dendrite method for cluster
analysis. Communications in Statistics, 3(1), 1–27.
https://doi.org/10.1080/03610927408827101 ✅
→ Индекс Калинского–Харабаша: базовая внутренняя мера, часто используется как
«эталон» в сравнениях.

**[37] ○ Pelleg, D., Moore, A. (2000).** X-means: Extending K-means with
efficient estimation of the number of clusters. Proceedings of ICML 2000,
727–734. ◻︎
→ Автоматический выбор K по BIC внутри k-means. Пример «жадного» поиска K,
который оптимизирует не нашу цель.

**[38] ○ Blondel, V. D., Guillaume, J.-L., Lambiotte, R., Lefebvre, E. (2008).**
Fast unfolding of communities in large networks. Journal of Statistical
Mechanics: Theory and Experiment, 2008(10), P10008.
https://doi.org/10.1088/1742-5468/2008/10/P10008 ✅
→ Louvain: кластеризация корреляционного графа. Альтернатива агломеративному
срезу в `agents/selector.py`; полезна для сравнения стратегий группировки.

**[39] ○ Bansal, N., Blum, A., Chawla, S. (2004).** Correlation clustering.
Machine Learning, 56(1–3), 89–113.
https://doi.org/10.1023/B:MACH.0000033116.57574.95 ✅
→ Формальная постановка «группировать по согласию/корреляции» без задания K.
Концептуальная рамка для selector.

**[40] · Steward, D. V. (1981).** The design structure system: A method for
managing the design of complex systems. IEEE Transactions on Engineering
Management, EM-28(3), 71–74. https://doi.org/10.1109/TEM.1981.6448589 ✅
→ Design structure matrix: инженерная декомпозиция системы. Метафора для
разбиения каналов; не даёт критерия качества детекции.

---

## 5. Детекция аномалий в MVTS: baseline и группировка каналов

**[41] ⭐ Su, Y., Zhao, Y., Niu, C., Liu, R., Sun, W., Pei, D. (2019).** Robust
anomaly detection for multivariate time series through stochastic recurrent
neural network. KDD'19, 2828–2837.
https://doi.org/10.1145/3292500.3330672 ✅
→ OmniAnomaly: reconstruction-baseline и датасет SMD. Наш основной внешний
ориентир по постановке.

**[42] ○ Audibert, J., Michiardi, P., Guyard, F., Marti, S., Zuluaga, M. A.
(2020).** USAD: UnSupervised anomaly detection on multivariate time series.
KDD'20, 3395–3404. https://doi.org/10.1145/3394486.3403392 ✅
→ Состязательный автоэнкодер: альтернативная reconstruction-схема, полезна как
baseline для будущих сравнений.

**[43] ○ Li, D., Chen, D., Jin, B., Shi, L., Goh, J., Ng, S.-K. (2019).**
MAD-GAN: Multivariate anomaly detection for time series data with generative
adversarial networks. ICANN 2019, LNCS 11730, 703–716.
https://doi.org/10.1007/978-3-030-30490-4_56 ✅
→ GAN-подход к MVTS; полезен как ещё один класс baseline и как источник
критики нестабильности обучения.

**[44] ⭐ Hundman, K., Constantinou, V., Laporte, C., Colwell, I., Soderstrom,
T. (2018).** Detecting spacecraft anomalies using LSTMs and nonparametric
dynamic thresholding. KDD'18, 387–395.
https://doi.org/10.1145/3219819.3219845 ✅
→ LSTM + динамический порог и событийная постобработка. Прямая опора для §4.4
(фрагментация, минимальная длина события).

**[45] ○ Deng, A., Hooi, B. (2021).** Graph neural network-based anomaly
detection in multivariate time series. AAAI-21, 35(5), 4027–4035.
https://doi.org/10.1609/aaai.v35i5.16523 ✅
→ GDN: граф зависимостей каналов и атрибуция. Аргумент, что структура каналов
важна; альтернатива явной группировке.

**[46] ○ Xu, J., Wu, H., Wang, J., Long, M. (2022).** Anomaly Transformer: Time
series anomaly detection with association discrepancy. ICLR 2022.
arXiv:2110.02642. ⏳
→ Ассоциативная дискрепансия вместо reconstruction; сильный современный
baseline, полезен для ограничений «мы сравниваем только reconstruction».

**[47] ○ Tuli, S., Casale, G., Jennings, N. R. (2022).** TranAD: Deep
transformer networks for anomaly detection in multivariate time series data.
Proceedings of the VLDB Endowment, 15(6), 1201–1214.
https://doi.org/10.14778/3514061.3514067 ✅
→ Transformer-baseline с adversarial training.

**[48] ○ Zhang, C., Song, D., Chen, Y. и др. (2019).** A deep neural network for
unsupervised anomaly detection and diagnosis in multivariate time series data
(MSCRED). AAAI-19. arXiv:1811.08055. ⏳
→ Межсенсорные корреляции через матрицы сходства; ранний аргумент за учёт
структуры каналов.

**[49] ○ Zhao, H., Wang, Y., Duan, J. и др. (2020).** Multivariate time-series
anomaly detection via graph attention network (MTAD-GAT). ICDM 2020.
arXiv:2009.02040. ⏳
→ Граф внимания по каналам и времени; пример «мягкой» группировки вместо
жёсткой.

**[50] ○ Wu, H., Hu, T., Liu, Y., Zhou, H., Wang, J., Long, M. (2023).**
TimesNet: Temporal 2D-variation modeling for general time series analysis. ICLR
2023. arXiv:2210.02186. ⏳
→ Общий сильный baseline временных рядов; нужен, чтобы не выглядеть
устаревшими на фоне современных работ.

**[51] ○ Nie, Y., Nguyen, N. H., Sinthong, P., Kalagnanam, J. (2023).** A time
series is worth 64 words: Long-term forecasting with transformers. ICLR 2023.
arXiv:2211.14730. ⏳
→ Channel independence: каждый канал отдельно, без группировки. Важный
контрастный baseline: «один агент на канал» — это K = D, а не K → 0.

**[52] ⭐ Wu, X., Qiu, X., Li, Z., Wang, Y., Hu, J., Guo, C. (2024).** CATCH:
Channel-Aware multivariate Time Series Anomaly Detection via Frequency
Patching. arXiv:2410.12261. ⏳
→ Кластеризация каналов и патчи в частотной области: подтверждает, что
группировка каналов — активная и признанная тема. Хорошая ссылка для §1 и §6.4.

**[53] ○ Murad, M. M. N., Yilmaz, Y. (2025).** Cluster-Aware Causal Mixer for
Online Anomaly Detection in Multivariate Time Series. arXiv:2506.00188. ⏳
→ Отдельный embedding на кластер каналов: ближайшая инженерная реализация
«свой модуль на группу». Полезна как «родственная архитектура», но без
оптимизации K и без выравнивания бюджета.

---

## 6. Метрики и протокол оценки TSAD

**[54] ⭐ Tatbul, N., Lee, T. J., Zdonik, S., Alam, M., Gottschlich, J.
(2018).** Precision and recall for time series. Advances in Neural Information
Processing Systems 31. ◻︎
→ Событийные (range-based) precision/recall: теоретическая основа event-F1,
который используется в H1/H10. Обязательная ссылка, если метрика событийная.

**[55] ⭐ Kim, S., Choi, K., Choi, H.-S., Lee, B., Yoon, S. (2022).** Towards a
rigorous evaluation of time-series anomaly detection. AAAI-22, 36(7),
7194–7201. https://doi.org/10.1609/aaai.v36i7.20680 ✅
→ Критика point-adjust и рекомендации по честной оценке. Нужна, чтобы
обосновать событийную метрику и порог.

**[56] ○ Wu, R., Keogh, E. (2021).** Current time series anomaly detection
benchmarks are flawed and are creating the illusion of progress. IEEE
Transactions on Knowledge and Data Engineering.
https://doi.org/10.1109/TKDE.2021.3112126 ✅
→ Почему стандартные бенчмарки завышают качество. Аргумент за синтетический
контролируемый стенд и за осторожные выводы.

**[57] ○ Paparrizos, J., Boniol, P., Palpanas, T., Tsay, R. S., Elchammoushy,
A. (2022).** Volume under the surface: A new accuracy evaluation measure for
time-series anomaly detection. Proceedings of the VLDB Endowment, 15(11),
2774–2787. https://doi.org/10.14778/3551793.3551830 ✅
→ VUS: метрика, устойчивая к выбору порога. Альтернатива PR-AUC; можно указать
как направление развития оценки.

**[58] ○ Schmidl, S., Wenig, P., Papenbrock, T. (2022).** Anomaly detection in
time series: A comprehensive evaluation. Proceedings of the VLDB Endowment,
15(9), 1779–1797. https://doi.org/10.14778/3538598.3538602 ✅
→ Большое сравнительное исследование алгоритмов и метрик; полезно для
обоснования выбора baseline и метрики.

**[59] ○ Davis, J., Goadrich, M. (2006).** The relationship between
Precision-Recall and ROC curves. ICML'06, 233–240.
https://doi.org/10.1145/1143844.1143874 ✅
→ PR-AUC информативнее ROC-AUC при сильном дисбалансе классов. Обоснование
Q(K) = PR-AUC.

**[60] ○ Siffer, A., Fouque, P.-A., Termier, A., Largouet, C. (2017).** Anomaly
detection in streams with extreme value theory. KDD'17, 1067–1075.
https://doi.org/10.1145/3097983.3098144 ✅
→ EVT/SPOT: порог с контролем частоты тревог. Прямая опора для «бюджета
тревог» и для честного выбора порога на validation.

---

## 7. Статистика сравнений

**[61] ⭐ Wilcoxon, F. (1945).** Individual comparisons by ranking methods.
Biometrics Bulletin, 1(6), 80–83. https://doi.org/10.2307/3001968 ✅
→ Знаково-ранговый критерий: используется в парных сравнениях по зёрнам.
Помнить ограничение: при n = 5 минимальный p = 0.0625.

**[62] ⭐ Benjamini, Y., Hochberg, Y. (1995).** Controlling the false discovery
rate: A practical and powerful approach to multiple testing. Journal of the
Royal Statistical Society: Series B, 57(1), 289–300.
https://doi.org/10.1111/j.2517-6161.1995.tb02031.x ✅
→ BH-поправка на множественные сравнения; в H1/H10 применяется.

**[63] ○ Demšar, J. (2006).** Statistical comparisons of classifiers over
multiple data sets. Journal of Machine Learning Research, 7, 1–30. ◻︎
→ Как корректно сравнивать много методов на многих наборах; рекомендации по
Фридману/Неменьи. Полезно, если расширим сетку K и стратегий.

**[64] ○ Dietterich, T. G. (1998).** Approximate statistical tests for
comparing supervised classification learning algorithms. Neural Computation,
10(7), 1895–1923. https://doi.org/10.1162/089976698300017197 ✅
→ Почему наивные парные тесты на одних и тех же данных смещены; базовая
методологическая ссылка.

**[65] ○ Nadeau, C., Bengio, Y. (2003).** Inference for the generalization
error. Machine Learning, 52(3), 239–281.
https://doi.org/10.1023/A:1024068626366 ✅
→ Поправка на зависимость обучающих выборок при сравнении моделей; актуально,
если будем считать CI по фолдам.

**[66] ⭐ Schuirmann, D. J. (1987).** A comparison of the two one-sided tests
procedure and the power approach for assessing the equivalence of average
bioavailability. Journal of Pharmacokinetics and Biopharmaceutics, 15(6),
657–680. https://doi.org/10.1007/BF01068419 ✅
→ TOST: как корректно утверждать эквивалентность. Нужна, если захотим
доказывать, что K = 2 и K = 4 «не различаются» (сейчас нельзя).

**[67] ○ Efron, B., Tibshirani, R. J. (1994).** An Introduction to the
Bootstrap. Chapman & Hall/CRC. https://doi.org/10.1201/9780429246593 ✅
→ Бутстрэп-интервалы для Q(K) и K*. Базовая ссылка для §8.

---

## 8. Оптимизация гиперпараметров

**[68] ○ Snoek, J., Larochelle, H., Adams, R. P. (2012).** Practical Bayesian
optimization of machine learning algorithms. Advances in Neural Information
Processing Systems 25, 2951–2959. arXiv:1206.2944. ⏳
→ Байесовская оптимизация дорогой функции. Применима после расширения сетки K;
требует гладкости и оценки шума.

**[69] ○ Bergstra, J., Bengio, Y. (2012).** Random search for hyper-parameter
optimization. Journal of Machine Learning Research, 13, 281–305. ◻︎
→ Случайный поиск как сильная базовая линия. Полезна, если сетка K станет
дорогой.

**[70] ○ Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., Talwalkar, A.
(2018).** Hyperband: A novel bandit-based approach to hyperparameter
optimization. Journal of Machine Learning Research, 18(185), 1–52.
arXiv:1603.06560. ⏳
→ Успешное сокращение бюджета между конфигурациями. Ограничение: у нас метрика
известна только после полного обучения.

**[71] ○ Feurer, M., Klein, A., Eggensperger, K., Springenberg, J., Blum, M.,
Hutter, F. (2015).** Efficient and robust automated machine learning.
Advances in Neural Information Processing Systems 28, 2962–2970. ◻︎
→ auto-sklearn: AutoML как поиск конвейера. Не решает нашу задачу (структура
ансамбля), но задаёт терминологию.

**[72] ○ Olson, R. S., Moore, J. H. (2019).** TPOT: A tree-based pipeline
optimization tool for automating machine learning. In: Automated Machine
Learning, Springer, 151–160. https://doi.org/10.1007/978-3-030-05318-5_8 ✅
→ Генетический поиск конвейеров. Пример «дерева решений» в AutoML — не путать
с деревом слияний каналов.

**[73] ○ Jamieson, K., Talwalkar, A. (2016).** Non-stochastic best arm
identification and hyperparameter optimization. AISTATS, PMLR 51, 240–248. ◻︎
→ Идентификация лучшей конфигурации при детерминированной (не шумной) отдаче;
полезно, если K* ищем адаптивно.

---

## 9. Ёмкость, масштабирование, калибровка

**[74] ○ Kaplan, J., McCandlish, S., Henighan, T. и др. (2020).** Scaling laws
for neural language models. arXiv:2001.08361. ⏳
→ Степенные законы loss от параметров и данных. Общая рамка «бюджет → ёмкость
→ ошибка», на которую опирается §4.2.

**[75] ○ Hoffmann, J., Borgeaud, S., Mensch, A. и др. (2022).** Training
compute-optimal large language models. arXiv:2203.15556. ⏳
→ Compute-optimal баланс параметров и данных. Показывает, что «оптимум при
фиксированном бюджете» — корректно поставленная задача.

**[76] ○ Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., Sutskever,
I. (2020).** Deep double descent: Where bigger models and more data hurt. ICLR
2020. arXiv:1912.02292. ⏳
→ Немонотонность качества по ёмкости модели. Концептуальная поддержка того,
что немонотонность Q(K) не парадокс.

**[77] ○ Belkin, M., Hsu, D., Ma, S., Mandal, S. (2019).** Reconciling modern
machine-learning practice and the classical bias–variance trade-off. PNAS,
116(32), 15849–15854. https://doi.org/10.1073/pnas.1903070116 ✅
→ Двойное снижение и пределы классической U-кривой; полезно для аккуратной
формулировки «немонотонность ≠ ошибка».

**[78] ○ Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017).** On
calibration of modern neural networks. ICML, PMLR 70, 1321–1330.
arXiv:1706.04599. ⏳
→ Современные сети плохо калиброваны; шкалы уверенности несопоставимы. Прямая
поддержка §4.5 (несопоставимость шкал свидетельств).

**[79] · Hestness, J., Narang, S., Ardalani, N. и др. (2017).** Deep learning
scaling is predictable, empirically. arXiv:1712.00409. ⏳
→ Ранняя эмпирическая работа о степенных законах масштабирования; контекст для
§4.2, необязательна.

---

## 10. Агрегация свидетельств и мультиагентные системы

**[80] ○ Dempster, A. P. (1967).** Upper and lower probabilities induced by a
multivalued mapping. The Annals of Mathematical Statistics, 38(2), 325–339.
https://doi.org/10.1214/aoms/1177698950 ✅
→ Основа теории свидетельств; нужна, если обсуждать Dempster–Shafer как
будущий агрегатор.

**[81] ○ Shafer, G. (1976).** A Mathematical Theory of Evidence. Princeton
University Press. ◻︎
→ Каноническая монография по теории свидетельств; ссылаться вместе с [80].

**[82] ○ Sentz, K., Ferson, S. (2002).** Combination of evidence in
Dempster–Shafer theory. Sandia National Laboratories, Technical Report
SAND2002-0835. ◻︎
→ Практическое руководство по правилам комбинирования и их патологиям
(конфликт, неассоциативность). Полезно для честного раздела ограничений.

**[83] ○ Han, Z., Zhang, C., Fu, H., Zhou, J. T. (2021).** Trusted multi-view
classification. ICLR 2021. arXiv:2102.02051. ⏳
→ Обучение свидетельств на разных представлениях и их агрегация; современный
аналог «агент на модальность».

**[84] · Wolpert, D. H. (1996).** The lack of a priori distinctions between
learning algorithms. Neural Computation, 8(7), 1341–1390.
https://doi.org/10.1162/neco.1996.8.7.1341 ✅
→ No free lunch: универсального оптимума K быть не может. Хорошая фраза для
заключения, но не аргумент в основном тексте.

---

## 11. Привязка к разделам статьи

| Раздел статьи | Что цитировать | Зачем |
|---|---|---|
| §1 Задача | [1, 2, 26, 52] | постановка «сколько агентов» существует, но в других контекстах |
| §3 Результаты H10 | [17, 20] | сравнить с известными «насыщениями» и «many could be better» |
| §4.1 Корреляционный пол | [10, 11, 12, 4] | формула ρσ²+(1−ρ)σ²/K и потолок 1/ρ |
| §4.2 Ёмкость при бюджете | [26, 74, 75, 76] | бюджет → размер эксперта → ошибка |
| §4.3 Размывание | [52, 53] | группировка каналов и потеря сигнала |
| §4.4 Фрагментация | [44, 54, 55, 60] | событийная постобработка, порог, бюджет тревог |
| §4.5 Несопоставимость шкал | [78, 4, 5] | калибровка и разные шкалы свидетельств |
| §4.6 Условие оптимума | [20, 74, 75] | насыщение выигрыша и форма кривой |
| §4.7 Эффективное число | [4, 3, 21] | N_eff = 1/Σw² и потолок 1/ρ |
| §5 Конфаундер K*=K_c | [1, 2, 34] | в других областях оптимум тоже зависит от структуры |
| §6.2 Критерии K_c | [29–36] | силуэт, gap, BIC/ICL, стабильность |
| §6.3 Поиск по Q(K) | [68–73] | BO, random search, Hyperband, AutoML |
| §6.4 Почему оптимум другой | [34, 29, 39] | критерий кластеризации ≠ критерий детекции |
| §8 Статистика | [61–67] | Wilcoxon, BH, TOST, bootstrap |
| §10 Ограничения | [9, 55, 56, 82] | отказы MAS, спорная оценка TSAD, конфликт свидетельств |

---

## 12. Чего в литературе нет (наш вклад)

1. **Нет работ, где K оптимизируется при фиксированном суммарном бюджете
   параметров для reconstruction-based TSAD.** LLM-MAS не считает параметры,
   MoE не считает события и тревоги, TSAD не варьирует K.
2. **Конфаундер K* = K_c не изолирован.** Кластерная литература выбирает K_c по
   структуре связей; никто не проверял, следует ли оптимум детекции за истинным
   числом блоков.
3. **Нет связи событийных метрик с числом агентов.** Tatbul и Kim задают метрику,
   но не рассматривают K как фактор фрагментации событий.
4. **Калибровка свидетельств и N_eff в TSAD не измерялись.** Формула 1/ρ известна
   для голосования, но не для reconstruction-ошибок на группах каналов.
5. **Parameter-matched сравнение ансамблей в TSAD — редкость.** H1/H10 с
   выравниванием бюджета закрывают этот пробел частично; в статье это стоит
   подчеркнуть.
6. **Осторожно с переносом LLM-результатов.** Там механизм — coordination
   overhead и длина контекста, у нас — размывание, фрагментация и калибровка.
   Общая только форма кривой, не причины.

---

## 13. Что искать дальше

**Запросы (English):**
- `"number of agents" scaling anomaly detection`
- `ensemble size scaling law error correlation`
- `"effective number of voters" correlation ensemble`
- `channel clustering multivariate time series anomaly detection`
- `grouped sensors anomaly detection local models`
- `mixture of experts fixed parameter budget number of experts`
- `expert pruning ensemble selection budget`
- `event-based evaluation anomaly detection threshold`
- `false alarm rate constrained anomaly detection`

**Где искать:** Crossref, OpenAlex, arXiv, Semantic Scholar, DBLP, ACL Anthology,
PMLR, JMLR, NeurIPS/ICLR/ICML proceedings, VLDB/KDD/AAAI digital libraries.

**Правило:** новая ссылка попадает сюда только после проверки DOI или
arXiv/DataCite; иначе помечается «не проверено» и в статью не идёт.

---

## 14. Стиль цитирования

В тексте статьи — авторско-годовой стиль, как уже принято в черновике:

> …ошибка среднего имеет пол ρσ² [Ueda, Nakano, 1996]…

В списке литературы — единый формат:

> **Автор, И. О., Автор, И. О. (год).** Название работы. *Издание*, том(выпуск),
> страницы. https://doi.org/…

Для ГОСТ-подобного варианта:

> Автор И. О. Название работы // Издание. — Год. — Т. X, № Y. — С. Z.

Пример BibTeX (остальные записи могу сгенерировать в `.bib` по запросу):

```bibtex
@article{ueda1996generalization,
  author  = {Ueda, Naonori and Nakano, Ryohei},
  title   = {Generalization error of ensemble estimators},
  journal = {Proceedings of International Conference on Neural Networks (ICNN'96)},
  volume  = {1},
  pages   = {90--95},
  year    = {1996},
  doi     = {10.1109/ICNN.1996.548872}
}

@article{morante2026correlation,
  author  = {Morante, Santiago and Garc{\'i}a-Rubio, Marta Romero},
  title   = {Correlation limits the reliability of ensemble decision making with large language models},
  journal = {Discover Informatics},
  volume  = {1},
  number  = {1},
  pages   = {35},
  year    = {2026},
  doi     = {10.1007/s44564-026-00040-z}
}
```

---

> **Одна фраза для related work:** литература знает, что «больше» не значит
> «лучше» — от прунинга ансамблей до инвертированной U-кривой LLM-агентов, — но
> никто не проверял, существует ли внутренний оптимум числа агентов при
> фиксированном бюджете параметров в детекции аномалий MVTS, и не отделял его
> от угадывания истинного числа блоков.
