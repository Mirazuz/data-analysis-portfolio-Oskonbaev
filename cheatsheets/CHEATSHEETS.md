# Задача 1. Загрузка и первичный осмотр данных

import pandas as pd
import numpy as np

* Загрузка из Google Drive
```
file_id = 'ID_ФАЙЛА'
url = f'https://drive.google.com/uc?id={file_id}'
df = pd.read_csv(url)
```
* Первый и последний взгляд на данные
```
df.head()          # первые 5 строк
df.tail()          # последние 5 строк
```

* Структура и типы
```
df.shape           # (строки, колонки)
df.info()          # типы, non-null, память
df.describe()      # статистики числовых колонок
df.describe(include=['object']).T  # статистики категориальных
```
* Пропуски и дубликаты
```
df.isna().sum()    # сколько NaN в каждой колонке
df.duplicated().sum()  # количество полных дубликатов строк
```
# Задача 2. Визуализация
```
import matplotlib.pyplot as plt
import seaborn as sns
```
* Линейный график (тренд, временной ряд)
```
plt.figure(figsize=(10, 5))
plt.plot(df['Date'], df['Value'], label='Value', color='blue', linewidth=2)
plt.xlabel('Date')
plt.ylabel('Value')
plt.title('Динамика Value')
plt.legend()
plt.grid(True)
plt.show()
```
*  Гистограмма распределения
```
plt.figure(figsize=(8, 4))
sns.histplot(df['Column'], bins=30, kde=True, color='green')
plt.title(f'Распределение Column (skew={df["Column"].skew():.2f})')
plt.show()
```
*  Корреляционная матрица (heatmap)
```
plt.figure(figsize=(12, 8))
corr = df.select_dtypes(include='number').corr(method='pearson')  # или 'spearman'
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', center=0)
plt.title('Корреляционная матрица')
plt.show()
```
* Столбчатая диаграмма (bar chart)
```
plt.figure(figsize=(8, 4))
counts = df['Category'].value_counts()
plt.bar(counts.index, counts.values, color='steelblue')
plt.title('Количество по категориям')
plt.ylabel('Count')
plt.show()
```
* Scatter plot (связь двух переменных)
```
plt.figure(figsize=(8, 6))
sns.scatterplot(x='X', y='Y', data=df, hue='Category', alpha=0.7)
plt.title('Связь X и Y')
plt.show()
```
* Boxplot (выбросы по категориям)
```
plt.figure(figsize=(10, 5))
sns.boxplot(x='Category', y='Value', data=df)
plt.title('Распределение Value по категориям')
plt.show()
```

