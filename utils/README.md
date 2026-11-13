# Общие правила STYLE

Все функции графиков принимают `style=None`. Передавайте только нужные изменения: функция дополняет их значениями своего словаря `*_STYLE`. Функции и словари стилей экспортируются из `utils`. Исходные словари не изменяются, неизвестные ключи вызывают ошибку.

```python
from utils import raincloud_plot, upset_plot

RAIN_STYLE = {'orientation': 'vertical', 'density_width': 3, 'row_gap': .28}
UPSET_STYLE = {'orientation': 'horizontal', 'element_size': 24, 'active_color': '#3671a8'}

fig, ax = raincloud_plot(samples, style=RAIN_STYLE)
fig, axes = upset_plot(features, style=UPSET_STYLE)
```

Оформление, включая `orientation`, `colors` и `figsize`, задаётся через STYLE. Выбор статистик raincloud (`center`, `box`, `whiskers`) также задаётся через STYLE. Настройки расчёта остаются аргументами функций: `coverage`, `seed`, `sort_by`, `top`, `include_empty`, `n_bootstrap`, `confidence`.

Шрифт по умолчанию — **Arial**. Четыре начертания лежат в `utils/fonts` и регистрируются в Matplotlib при импорте `utils`; тогда же Arial становится стандартным шрифтом для остальных графиков и заголовков в ноутбуках. `font_family` позволяет его переопределить.

Общие поля: `figsize`, `font_family`, `label_size`, `tick_size`, `title_size`, `axis_color`, `axis_width`, `grid`, `grid_alpha`, `title`, `titles`. Шрифты и толщина линий измеряются в пунктах. Сетка применяется к числовым осям, сохраняя фиксированные позиции признаков и целочисленные шкалы UpSet.

Для плотных панно с маленькими однотипными графиками подходит общая легенда (`pair_plot` делает именно так). В крупных панелях используйте внутренние легенды. Scatter и contour собирают обозначения всех слоев текущих осей без повторов. `legend=False` пропускает обновление легенды: при наложении слоев ее достаточно включить в последнем вызове. Положение задается через `legend_location`, например `'best'`, `'upper left'`, `'lower right'`.

## Автоматические и фиксированные размеры

- `dot_size=None` в UpSet и `scatter_size=None` в raincloud включают адаптацию к доступному пространству. Число задаёт **площадь маркера в пунктах²**, как `s` у Matplotlib scatter; фиксированный размер сохраняется без дополнительного уменьшения.
- В UpSet `label_size`, `tick_size`, `count_size`, `connection_width`, `bar_width` также по умолчанию равны `None`: значения рассчитываются по фактической ячейке матрицы. Число переопределяет только соответствующий расчёт. Например, фиксированный `dot_size` не отключает автоматические шрифты.
- В raincloud `scatter_alpha=None` адаптирует прозрачность к числу наблюдений; явное число от 0 до 1 задаёт её напрямую. Размер и прозрачность одинаковы внутри одной выборки.
- `figsize=None` сохраняет автоматический размер фигуры. У UpSet `element_size=20` задаёт целевой размер ячейки в пунктах. Явный `figsize` имеет приоритет: фигура сохраняет этот размер, а автоматические элементы адаптируются к полученной матрице.
- При рисовании внутри `SubFigure` или существующего `Axes` размер задаёт родитель. `figsize` и `element_size` из стиля не меняют его: один стиль можно использовать и отдельно, и в составной фигуре.

```python
# Фиксированные точки и числа; остальные размеры остаются автоматическими.
fig, axes = upset_plot(features, style={'dot_size': 64, 'count_size': 11})
```

# Raincloud plot

Показывает плотность распределения, отдельные наблюдения и сводку. При нескольких выборках плотности накладываются на общую шкалу; ниже идут точки всех выборок, затем их коробки. `style={'orientation': 'vertical'}` поворачивает эту структуру.

```python
from utils import raincloud_plot

samples = {'Группа A': [1, 2, 2, 3], 'Группа B': [2, 3, 4, 5]}
fig, ax = raincloud_plot(samples, style={
    'colors': {'Группа A': '#3671a8', 'Группа B': '#d97362'},
    'density_width': 2.5, 'scatter_alpha': .4, 'title': 'Две выборки',
})
```

Можно передать одну числовую выборку. Пропуски игнорируются; бесконечные значения и пустые выборки вызывают ошибку. `colors` принимает один цвет, список (циклически) или словарь по именам выборок; неуказанные в словаре группы получают стандартный цвет. Такая же логика цветов используется в AUROC.

- `style={'center': 'median', 'box': 'iqr', 'whiskers': 'range'}` — значения по умолчанию: медиана, Q1–Q3, минимум–максимум. Параметра `metrics` больше нет.
- `center`: `'median'` или `'mean'`.
- `box` и `whiskers` независимо принимают **один и тот же набор**: `'iqr'` (Q1–Q3), `'std'` (среднее ± выборочное SD), `'range'` (min–max), `'percentile'` (эмпирический интервал наблюдений), `'ci'` (доверительный интервал выбранного `center`). SD всегда отсчитывается от среднего, независимо от центральной отметки.
- `coverage=.95` задаёт долю наблюдений для `'percentile'`: Q2.5–Q97.5. Это не доверительный интервал оценки. IQR, SD и размах от `coverage` не зависят. Режим `'normal'` удалён.
- `confidence=.95` задаёт доверительный уровень только для `'ci'`. Используется percentile bootstrap: `n_bootstrap=2000` выборок с возвращением исходного размера, расчёт выбранного центра в каждой выборке, затем соответствующие квантили оценок. Метод не требует нормальности, но предполагает независимые, одинаково распределённые наблюдения; интервал приближённый и может быть неточным для маленьких или сильно дискретных выборок. Для постоянной выборки (включая один объект) интервал вырождается в точку и не отражает неизвестный разброс популяции.
- Если и коробка, и усы выбраны как `'ci'`, они используют один и тот же рассчитанный интервал. CI не обязан быть симметричным относительно центра или охватывать его. Усы не обязаны охватывать коробку.
- `seed` управляет воспроизводимостью bootstrap и jitter; их генераторы независимы, поэтому включение CI не меняет расположение точек.

```python
# Коробка — CI медианы, усы — центральные 90% наблюдений.
fig, ax = raincloud_plot(samples, coverage=.90, confidence=.95,
                        n_bootstrap=5000, seed=42,
                        style={'center': 'median', 'box': 'ci',
                               'whiskers': 'percentile'})

# Любую интервальную статистику можно переставить между элементами.
fig, ax = raincloud_plot(samples, confidence=.90, seed=42,
                        style={'center': 'mean', 'box': 'std', 'whiskers': 'ci'})
```

Поля `RAINCLOUD_STYLE` сверх общих:

| Элемент | Поля |
|---|---|
| Компоновка | `orientation`, `row_gap`, `density_height`, `box_height` |
| Статистики | `center`, `box`, `whiskers` |
| Плотность | `colors`, `density_width`, `density_alpha` |
| Наблюдения | `scatter_size`, `scatter_alpha`, `scatter_marker`, `jitter` |
| Коробки и усы | `box_alpha`, `box_width`, `whisker_width`, `center_width` |
| Подписи | `show_stats`, `value_format`, `label_rotation` |
| Легенда | `legend`, `legend_size`, `legend_location` |

`row_gap` — расстояние между центрами дорожек; высоты и `jitter` заданы в тех же координатах дорожек. `show_stats=True` показывает `n = ...` у точек и `med = ...` / `avg = ...` у коробок; подписи окрашены в цвет распределения. `value_format='.3g'` задаёт формат центральной оценки. При `show_stats=False` остаются имена выборок. `label_rotation=None` выбирает 0° в горизонтальном и 45° в вертикальном виде. `legend=None` автоматически показывает легенду для нескольких выборок; `True` и `False` задают видимость явно. `legend_location=None` выбирает положение по ориентации.

Возвращает `(fig, ax)`. Подписи числовых осей можно задать через `ax.set(xlabel=..., ylabel=...)`.

# UpSet plot

`generate_counts` считает точные сочетания бинарных признаков, `upset_plot` показывает их частоты. **Intersection Size** соответствует точным сочетаниям, **Set Size** — общему числу объектов с каждым признаком. Тёмные точки показывают признаки в сочетании.

```python
import pandas as pd
from utils import generate_counts, upset_plot

features = pd.DataFrame({'A': [1, 1, 0, 1], 'B': [0, 1, 1, 1], 'C': [0, 0, 1, 1]})
counts = generate_counts(features)
fig, (intersections, matrix, sets) = upset_plot(counts, style={
    'orientation': 'vertical', 'intersection_color': '#3671a8',
    'set_color': '#777777', 'show_counts': True,
})
```

Можно передать исходный DataFrame напрямую. Входные признаки должны содержать `bool` или `0/1`, без пропусков. `generate_counts` возвращает `Series` с булевым `MultiIndex` и целыми частотами.

- `sort_by='count'` сортирует сочетания по убыванию частоты; `'degree'` — сначала по числу признаков, затем по частоте.
- `top=N` оставляет N сочетаний. **Set Size** при этом считает все входные объекты.
- `include_empty=True` добавляет сочетание без выбранных признаков; по умолчанию оно исключено.

Поля `UPSET_STYLE` сверх общих:

| Элемент | Поля |
|---|---|
| Компоновка | `orientation`, `element_size` |
| Цвета | `intersection_color`, `set_color`, `active_color`, `inactive_color`, `stripe_color` |
| Матрица | `dot_size`, `connection_width`, `show_stripes` |
| Столбцы | `bar_width`, `show_counts`, `count_size` |
| Подписи | `feature_rotation`, `count_rotation`, `set_tick_rotation`, `label_pad` |

В горизонтальном виде имена стоят справа от матрицы, Set Size — вплотную слева. В вертикальном имена находятся снизу (45° по умолчанию), Set Size — сверху. При `None` углы подписей выбираются по ориентации. `bar_width` измеряется в долях шага категорий; остальные размеры элементов — в пунктах или пунктах², как описано выше. `label_pad` задаёт отступ подписей в пунктах. Заголовок `title` располагается над диаграммой пересечений.

Возвращает `(fig, (intersections, matrix, sets))`.

# Scatter plot

`scatter_plot(x, y, groups=None, confidence=.95, style=None, ax=None, lines=None, highlights=None)` принимает парные числовые массивы или Series. Имена Series используются для подписей осей; `groups` задаёт классы наблюдений. По умолчанию отображаются только точки, рамка осей **всегда квадратная**.

```python
from utils import scatter_plot

STYLE = {
    'colors': {'A': '#3671a8', 'B': '#d97362'}, 'markers': {'A': 'o', 'B': 's'},
    'point_size': 30, 'alpha': .5, 'edge_color': 'black', 'edge_width': .4,
    'show_regression': True, 'regression_color': '#333333', 'regression_width': 2,
    'show_confidence': True, 'confidence_alpha': .25, 'confidence_width': 1,
    'show_prediction': True, 'prediction_alpha': .1, 'prediction_width': .8,
    'level': 0, 'level_axis': 'y', 'level_color': '#777777', 'level_style': '--',
    'title': 'Линейная регрессия', 'xlim': None, 'ylim': None,
}
fig, ax = scatter_plot(x, y, groups=classes, confidence=.95, style=STYLE)
```

Поля `SCATTER_STYLE` сверх общих:

| Элемент | Поля |
|---|---|
| Точки | `colors`, `markers`, `point_size`, `alpha`, `edge_color`, `edge_width` |
| Регрессия | `show_regression`, `regression_color`, `regression_width`, `regression_style` |
| Доверительная полоса | `show_confidence`, `confidence_color`, `confidence_alpha`, `confidence_width`, `confidence_style` |
| Прогнозная полоса | `show_prediction`, `prediction_color`, `prediction_alpha`, `prediction_width`, `prediction_style` |
| Диапазоны | `xlim`, `ylim`, `share_limits` |
| Оси | `xlabel`, `ylabel`, `major_step`, `minor_divisions` |
| Линия уровня | `level`, `level_axis`, `level_color`, `level_alpha`, `level_width`, `level_style`, `level_label` |
| Легенда | `legend`, `legend_size`, `legend_location`, `legend_labels` |
| Классы и повторы | `group_labels`, `deduplicate` |
| Готовые линии | `line_colors`, `line_styles`, `line_width` |
| Выделенные точки | `highlight_color`, `highlight_marker`, `highlight_size`, `highlight_edge_color`, `highlight_edge_width`, `highlight_annotate`, `highlight_label_size` |
| Центры | `show_centers`, `center_marker`, `center_size` |
| Отрезок центров | `connect_centers`, `connection_color`, `connection_width` |
| Середина отрезка | `show_midpoint`, `midpoint_color`, `midpoint_size` |
| Общий центр | `show_total_center`, `total_center_color`, `total_center_size` |

`point_size` — площадь в пунктах², `markers` — один маркер (`'o'`, `'s'`, `'^'`, …) или словарь по классам. `colors` поддерживает общий цвет, список и словарь, как в raincloud/AUROC. `alpha` — прозрачность точек. `edge_color='none'` или `edge_width=0` отключает обводку; ширины линий и обводок неотрицательны и измеряются в пунктах.

`major_step=None` оставляет автоматические большие деления; число задаёт их шаг. `minor_divisions` задаёт число делений большого интервала. `level=None` отключает линию уровня; число задаёт горизонтальную (`level_axis='y'`) или вертикальную (`'x'`) линию. `level_label=None` исключает её из легенды.

## Общие диапазоны панелей

`xlim=None` / `ylim=None` включает автоподбор по наблюдениям, видимым полосам и линии уровня с небольшим отступом. При `share_limits=True` (по умолчанию) все scatter-оси в одном родительском Figure получают **одинаковые X- и Y-диапазоны**: очередной вызов объединяет границы и обновляет уже построенные панели. Это работает и между SubFigure; другие типы графиков не участвуют в объединении.

Явные `xlim=(min, max)` и `ylim=(min, max)` имеют приоритет над автоматическим диапазоном для всех объединённых панелей. Противоречащие друг другу явные границы вызывают ошибку. `share_limits=False` оставляет диапазоны конкретной панели независимыми. Границы задавайте через STYLE, чтобы они учитывались при добавлении следующих панелей.

```python
fig = plt.figure(figsize=(12, 6), layout='constrained')
for subfig, (x_values, y_values) in zip(fig.subfigures(1, 2), datasets):
    scatter_plot(x_values, y_values, ax=subfig.subplots())
# Обе панели квадратные и имеют общие автоматически выбранные диапазоны.
```

## Регрессия и интервалы

Для каждого класса отдельно строится линейная OLS-регрессия на его наблюдаемом диапазоне X. Наличие линии и двух полос переключается независимо. Пропуски исключаются попарно, наблюдения без метки класса тоже пропускаются; бесконечные координаты отклоняются. Если недостаточно наблюдений или все X одинаковы, соответствующий расчёт пропускается с предупреждением, точки остаются.

`confidence` задаёт статистический уровень **обеих** полос; например, `.95` соответствует 95%. Параметры `confidence_width` и `prediction_width` задают толщину их обводки, а не статистическую ширину интервала. При цвете `None` полосы наследуют цвет регрессии, а регрессия — цвет класса.

Поточечные интервалы вычисляются по распределению Стьюдента с `n−2` степенями свободы. При `h = 1/n + (x−x̄)² / Σ(xᵢ−x̄)²` их полуширины равны `t·s·√h` для среднего отклика и `t·s·√(1+h)` для отдельного нового наблюдения. Здесь `s² = SSE/(n−2)`. Предполагаются линейная модель, независимые нормальные ошибки и постоянная дисперсия; полосы не являются одновременными для всей прямой. О различии этих интервалов: [NIST, uncertainty of a single response](https://www.itl.nist.gov/div898/handbook/pmd/section5/pmd512.htm).

Возвращает `(fig, ax)`. Передайте готовую ось `ax`, чтобы рисовать внутри SubFigure. `figsize` тогда определяется родителем.

## Дополнительные слои scatter

`lines` - словарь `подпись: (массив X, массив Y)` с уже рассчитанными линиями. Функция не обучает для них модели. Это позволяет показать общую регрессию по обоим классам, тогда как `show_regression` строит OLS отдельно для каждого класса.

`highlights` - словарь `подпись: (x, y)` с выделенными точками. Подписи входят в легенду; `highlight_annotate=True` дополнительно выводит их около точек. `highlight_size` и размеры маркеров центров заданы в пунктах, в отличие от площади `point_size`.

```python
scatter_plot(x, y, groups=classes,
             lines={'LinReg': (grid, linear_prediction),
                    'LogReg': (grid, logistic_probability)},
             highlights={'Добавлено: A=10': (-10, 0)},
             style={'line_colors': {'LinReg': '#76523c', 'LogReg': '#3b9c86'},
                    'deduplicate': True, 'share_limits': False})
```

`group_labels={0: 'Класс 0', 1: 'Класс 1'}` меняет только подписи. `deduplicate=True` объединяет совпадающие точки внутри класса **только при отрисовке**: регрессии и центры используют все исходные строки.

`legend_labels=None` показывает все обозначенные слои. Список, например `['Центры классов', 'Середина отрезка', 'Общий центр']`, оставляет только эти элементы в указанном порядке. Отсутствующие на графике элементы пропускаются; пустой список убирает легенду, не удаляя сами слои.

`show_centers=True` показывает средние координаты классов. `connect_centers=True` и `show_midpoint=True` требуют ровно два класса. Общий центр (`show_total_center=True`) учитывает размеры классов, середина отрезка - нет. Сплошной отрезок рисуется поверх наблюдений, маркеры центров - поверх отрезка.

# Contour plot

`contour_plot(response, xlim=None, ylim=None, features=(0, 1), fixed=None, threshold=0, levels=None, resolution=160, style=None, ax=None)` показывает скалярную функцию на двумерной сетке. Возвращает `(fig, ax)`, модель не обучает.

- `response` - функция, принимающая матрицу объектов и возвращающая одномерный массив значений; либо готовая тройка двумерных массивов `(xx, yy, z)`.
- `xlim`, `ylim` задают окно. При наложении на уже построенный scatter можно не указывать: используются текущие пределы осей.
- `fixed` - полный вектор фиксированных координат многомерного среза; `features` - индексы двух изменяемых координат. Без `fixed` функция получает двумерные строки.
- `threshold` - выделяемый уровень решающей границы. Он задается явно: обычно `0` для `decision_function` или `.5` для вероятности.
- `levels` - остальные изолинии. Уровни вне диапазона поверхности не рисуются; если граница отсутствует в окне, ложного обозначения в легенде не будет.

```python
from utils import scatter_plot, contour_plot

fig, ax = scatter_plot(x, y, groups=classes, style={'legend': False})
contour_plot(lambda X: model.predict_proba(X)[:, 1], ax=ax,
             fixed=medians, features=(0, 3), threshold=.5,
             levels=[.1, .25, .75, .9],
             style={'fill_mode': 'continuous', 'vmin': 0, 'vmax': 1,
                    'boundary_label': 'LogReg: p=0.5',
                    'level_format': lambda p: f'p={p:g}'})
```

`CONTOUR_STYLE`:

| Элемент | Поля |
|---|---|
| Заливка | `fill`, `fill_mode` (`'regions'` или `'continuous'`), `colors`, `cmap`, `fill_alpha`, `fill_levels`, `vmin`, `vmax` |
| Изолинии | `contour_color`, `contour_width`, `contour_style`, `label_levels`, `level_format`, `level_size` |
| Граница | `show_boundary`, `boundary_color`, `boundary_width`, `boundary_style`, `boundary_label` |
| Граница вне окна | `show_missing_boundary`, `missing_boundary_text` |
| Оси и легенда | `xlabel`, `ylabel`, `legend`, `legend_location`, `legend_size` |

`fill_mode='regions'` окрашивает две области относительно порога, `colors` задает цвета в порядке «ниже порога, не ниже порога». `'continuous'` показывает значения функции. `fill=False` оставляет только линии: так можно наложить границы нескольких моделей. Сетка и изолинии находятся под точками scatter; выделенная граница - над ними.

Для общей шкалы вероятностей у нескольких панелей можно использовать `fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap='coolwarm'), ax=axes)`. Значения остальных признаков в срезе задает вызывающий код: проекция наблюдения не обязана попадать в область его класса на фиксированном срезе.

# Pair plot

`pair_plot(data, features=None, rows=None, columns=None, groups=None, resolution=200, style=None, subfig=None)` возвращает `(fig, axes)`, где `axes` - двумерный массив осей. Диагональ содержит плотности классов, остальные панели - scatter. Подписи и числовые шкалы сохраняются на каждой панели.

```python
from utils import pair_plot

pair_plot(df, features=FEATURES, groups=df['class'],
          style={'point_size': 6, 'alpha': .4, 'label_size': 9, 'tick_size': 7,
                 'group_labels': {0: 'Класс 0', 1: 'Класс 1'}})
# Прямоугольный блок большой матрицы:
pair_plot(df, rows=FEATURES[:8], columns=FEATURES[8:], groups=df['class'])
```

Передавайте в `features` только анализируемые признаки, без колонки класса. `rows` и `columns` независимо переопределяют строки и столбцы матрицы. `groups` задается массивом меток в порядке строк `data`.

`PAIR_STYLE` поддерживает настройки scatter, а также `density_alpha`, `density_width`, `legend_columns`. `legend=True` создает **одну общую легенду** в отдельной полосе, `legend=False` отключает ее. `title` относится ко всему панно. Диапазоны scatter-панелей независимы; плотности строятся через Gaussian KDE, для постоянных выборок используется расчет плотности из raincloud. `figsize=None` выбирает размер по числу строк и столбцов; внутри `subfig` размер задает родитель.

# Correlation plot

`correlation_plot(data, features=None, method='pearson', style=None, ax=None)` рассчитывает корреляции через Pandas и возвращает `(fig, ax)`. `method='spearman'` переключает вид корреляции; `features` выбирает признаки. Диапазон цветов всегда `[-1, 1]`.

```python
from utils import correlation_plot

correlation_plot(df, features=FEATURES, method='spearman',
                 style={'title': 'Спирман', 'annotation_size': 7})
```

`CORRELATION_STYLE` содержит `cmap`, `annotate`, `annotation_size`, `value_format`, `label_rotation`, `colorbar`, `colorbar_label` и общие настройки шрифтов. Для панно отключите отдельные шкалы через `colorbar=False`, затем создайте общую: `fig.colorbar(axes[0, 0].images[0], ax=axes)`.

# AUROC

`auroc_plot` строит квадратные ROC-оси, выводит AUROC и его бутстрэп-интервал в легенде и показывает диагональ случайного ранжирования (AUROC = 0.5).

```python
from utils import auroc_plot

fig, ax = auroc_plot(
    y_test, {'Логрег': p_logreg, 'Лес': p_forest},
    n_bootstrap=500, confidence=.95, seed=42,
    style={
        'colors': {'Логрег': '#3b9c86', 'Лес': '#5277b8'},
        'line_width': 2.5, 'bootstrap_every': 25,
        'bootstrap_alpha': .1, 'band_alpha': .18, 'title': 'Сравнение моделей',
    },
)
```

Для одной модели достаточно `auroc_plot(y_test, p_logreg)`. Принимаются одномерные конечные оценки: вероятности положительного класса или `decision_function`, где большие значения соответствуют классу 1. `y_true` должен содержать оба класса 0 и 1. Результат `predict_proba` передаётся как `[:, 1]`. Все прогнозы должны относиться к одним объектам в одинаковом порядке.

- `n_bootstrap=500` задаёт число повторений; `0` отключает расчет интервалов, если готовый `bootstrap` не передан. `confidence=.95` задаёт уровень интервалов, `seed` — воспроизводимость.
- `show_bootstrap` и `show_band` независимо включают слои. `bootstrap_every=25` показывает повторения 0, 25, 50, … — 20 линий при 500 повторениях. Полоса использует все повторения независимо от прореживания и видимости линий.
- `line_width`, `line_style` задают основные линии; `bootstrap_width`, `bootstrap_alpha` — повторения; `band_alpha` — прозрачность полосы.
- `baseline_color`, `baseline_width`, `baseline_style` настраивают диагональ. `major_step`, `minor_divisions` задают деления. `colors`, `legend`, `legend_size`, `legend_location` настраивают группы и легенду.

Бутстрэп стратифицирован: объекты выбираются с возвращением внутри каждого класса с сохранением его размера. Все модели используют одинаковые индексы повторной выборки. Кривые интерполируются на общую сетку FPR, границы полосы — соответствующие процентили TPR. Это приближённые **поточечные интервалы**, а не одновременная полоса для всей кривой. Они отражают изменчивость тестовой выборки при фиксированных моделях; переобучение не выполняется.

Возвращает `(fig, ax)`. Область осей остаётся квадратной при любом `figsize`.

## Рабочая точка ROC

`threshold=None` по умолчанию не добавляет точку. Число задает порог в единицах переданных scores, словарь - отдельный порог для каждой модели. Для вероятностей используйте `.5`, для `decision_function` - `0`. Автоматической инверсии классов или выбора «лучшего» порога нет.

```python
auroc_plot(y_test, {'LogReg': probability}, threshold=.5, n_bootstrap=1000)
# Тот же результат через готовый расчет:
summary = bootstrap_curves(y_test, score, curves=('roc',), threshold=0, n_bootstrap=1000)
auroc_plot(y_test, {'LogReg': score}, bootstrap={'LogReg': summary},
           style={'point_label': 'p=0.5'})
```

Точка имеет координаты `(FPR, TPR)`. Горизонтальный и вертикальный отрезки - отдельные percentile-CI координат, **не совместная доверительная область**. Легенда содержит Se/Sp и интервалы. Расчет использует те же бутстрэп-выборки, что и ROC. `show_point`, `show_point_ci` независимо управляют видимостью; оформление: `point_color`, `point_marker`, `point_size`, `point_ci_width`, `point_label`.

При `n_bootstrap=0` точка рисуется без интервалов. Готовый `bootstrap` с ключом `point` добавляет точку и без отдельного `threshold`; явно указанный порог должен с ним совпадать. Если готовый расчет не содержит `point`, явно заданный `threshold` показывает только саму точку, без скрытого повторного бутстрэпа.

# PR

`pr_plot` принимает те же `y_true`, оценки моделей, `n_bootstrap`, `confidence`, `seed` и `ax`, что и `auroc_plot`. Стиль задается через `PR_STYLE`: общие шрифты и оси, `colors`, `line_width`, `line_style`, `show_bootstrap`, `bootstrap_every`, `bootstrap_alpha`, `bootstrap_width`, `show_band`, `band_alpha`, настройки baseline и легенды.

```python
from utils import pr_plot

fig, ax = pr_plot(y_test, {'LDA': lda_score, 'SVM': svm_score},
                  n_bootstrap=1000, confidence=.95, seed=42,
                  style={'show_bootstrap': False, 'title': 'Сравнение PR'})
```

Кривая ступенчатая; в легенде указана Average Precision (AP), не трапецеидальная площадь. Baseline равен доле класса 1. Стратифицированный бутстрэп использует одинаковые выборки для всех моделей без переобучения. Показываются percentile-CI метрики и поточечные интервалы precision на сетке recall. `n_bootstrap=0` оставляет только кривую и baseline.

## Общий расчет ROC и PR

Обе функции используют `bootstrap_curves(y_true, score, n_bootstrap=500, confidence=.95, seed=0, bootstrap_every=10, copies=None, curves=('roc', 'pr'), threshold=None)`. Он рассчитывает результаты для одной модели: обе кривые на одних бутстрэп-выборках или только выбранную через `curves=('roc',)` / `curves=('pr',)`. При самостоятельном расчете `auroc_plot` и `pr_plot` запрашивают только свой тип кривой.

Результат содержит общую сетку `grid` и словари `roc` / `pr` для выбранных кривых:
- `value` — AUROC / AP;
- `ci` — нижняя и верхняя границы percentile-интервала метрики;
- `band` — нижняя и верхняя поточечные границы на сетке;
- `lines` — бутстрэп-кривые на той же сетке, прореженные через `bootstrap_every`.

При заданном `threshold` добавляется `point`: `threshold`, `confidence`, `value` (FPR, TPR) и `ci` (нижняя и верхняя границы этих двух координат). Наличие `point` не меняет выборки и результаты ROC/PR.

Все повторения участвуют в расчете интервалов независимо от прореживания. `copies` задает число копий каждого исходного объекта: бутстрэп переносит их вместе. Число повторений должно быть положительным. Для сравнения моделей в отдельных вызовах `bootstrap_curves` используйте одинаковые `y_true`, фиксированный `seed` и `copies`: тогда выборки будут парными.

Готовые расчеты принимают **обе** функции через `bootstrap={'LDA': summary}`; они имеют приоритет над `n_bootstrap`. Это позволяет переиспользовать расчет и сохранять групповой бутстрэп при кросс-валидации:

```python
from utils import auroc_plot, bootstrap_curves, pr_plot

summary = bootstrap_curves(y_test, lda_score, n_bootstrap=1000, seed=42)
scores, intervals = {'LDA': lda_score}, {'LDA': summary}
auroc_plot(y_test, scores, bootstrap=intervals)
pr_plot(y_test, scores, bootstrap=intervals)
```

# Несколько графиков в одном Figure

Raincloud и UpSet принимают `subfig` и возвращают его вместо нового Figure. AUROC, PR и scatter принимают готовую ось `ax`, в том числе созданную внутри SubFigure. Размер всей композиции задаёт родительская фигура.

```python
import matplotlib.pyplot as plt
from utils import raincloud_plot, upset_plot

fig = plt.figure(figsize=(14, 5), layout='constrained')
left, right = fig.subfigures(1, 2)
raincloud_plot(samples, style={'orientation': 'vertical'}, subfig=left)
upset_plot(features, style={'orientation': 'horizontal'}, subfig=right)
plt.show()
```

Для ROC внутри SubFigure используйте `auroc_plot(y_test, scores, ax=subfig.subplots())`.
