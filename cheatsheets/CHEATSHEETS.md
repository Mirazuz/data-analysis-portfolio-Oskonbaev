# Загрузка и первичный осмотр данных
```
import pandas as pd
import numpy as np
```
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
# Визуализация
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
# Обработка пропусков и выбросов
```
# Заполнение пропусков 
df['Age'] = df['Age'].fillna(df['Age'].median()).astype('int64')  # числовые — медианой
df['Cabin'] = df['Cabin'].fillna('Unknown')                        # категориальные — строкой
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])   # категориальные — модой

#  Проверка результата 
df.isna().sum()  # всё должно быть 0

# Обработка выбросов (нулевые/невозможные значения) 
df['chol'] = df['chol'].replace(0, df.loc[df['chol'] > 0, 'chol'].median())

#  Ограничение выбросов 99-м перцентилем 
for col in ['ALP', 'BIL', 'CREA', 'GGT']:
    upper = df[col].quantile(0.99)
    df[col] = np.where(df[col] > upper, upper, df[col])
```

# Feature Engineering и кодирование категорий

```
# Извлечение чисел из строк 
df['Horsepower'] = pd.to_numeric(df['Horsepower'].str.replace(r'[,+]', '', regex=True), errors='coerce')

#  Извлечение признаков из строки 
df['is_Electric'] = df['Engine Size (L)'].str.contains('Electric', na=False).astype('int64')
df['Engine_Size'] = df['Engine Size (L)'].str.extract(r'(\d+\.?\d*)', expand=False).astype('float64')

#  One-Hot Encoding для категорий 
X = pd.get_dummies(X, columns=['Car_Make'], drop_first=True, dtype=int)

#  Label Encoding (если только 2 категории) 
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

#  Приведение типов для экономии памяти 
df['Sex'] = pd.Categorical(df['Sex'])
df['Embarked'] = pd.Categorical(df['Embarked'])
```
# Обучение моделей и оценка

```
# Библиотеки, необходимые для обучения модели
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Train/Test Split Разделение данных на тестовую и тренировочную выборку, test_size - 0.2 20% для тестовой выборки 80 % тренировочной; данные X, y; random_state для воспроизводимости эксперимента
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=15)

#  Масштабирование (для линейных моделей!) Для ансамбль моделей по типу Random Forest можно не применять
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# Логарифмирование таргета (если сильная асимметрия) 
y_train_log = np.log1p(y_train)
y_test_log  = np.log1p(y_test)

#  Модели 
LinearRegression().fit(X_train_scaled, y_train_log)
Ridge(alpha=1.0).fit(X_train_scaled, y_train_log)
RandomForestRegressor(n_estimators=200, random_state=15).fit(X_train, y_train_log)

```

# Сохранение и загрузка модели

```
# Библиотека для загрузки и выгрузки обученных моделей
import pickle 

# Сохранение 
with open('best_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(X_train.columns.tolist(), f)

#  Скачать на локальный компьютер 
from google.colab import files
files.download('best_model.pkl')

# Загрузка в другом ноутбуке 
with open('best_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

#  Использование 
X_new = pd.read_csv('new_data.csv')
X_new = X_new[feature_names]           # тот же порядок колонок!
X_new_scaled = scaler.transform(X_new) # если модель линейная
y_pred = np.expm1(model.predict(X_new_scaled))
```

# Статистический анализ (меры центра, разброса, асимметрия)

```
# Меры центра 
df.groupby('Sex')['Age'].mean().round()     # среднее по группам
df['Pressure'].median()                      # медиана
df['HeartRate'].mode()[0]                    # мода

#  Меры разброса 
df['Age'].std()                              # стандартное отклонение
df['HeartRate'].var()                        # дисперсия
IQR = df['Pressure'].quantile(0.75) - df['Pressure'].quantile(0.25)  # межквартильный размах

# Асимметрия и эксцесс 
num_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak']
shape = pd.DataFrame({'skew': df[num_cols].skew(), 'kurtosis': df[num_cols].kurtosis()})
print(shape.round(2))
```

#

```
# Библиотеки для кластеризации
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from yellowbrick.cluster import KElbowVisualizer

#  Масштабирование
X_scaled = StandardScaler().fit_transform(X)

#  Метод локтя (Позволяет посмотреть оптимальное кол-во кластеров для Kmeans++)
model = KMeans(init='k-means++', random_state=42)
visualizer = KElbowVisualizer(model, k=(1, 10), timings=False)
visualizer.fit(X_scaled)
visualizer.show()

#  K-Means с выбранным k 
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

# DBSCAN 
dbscan = DBSCAN(eps=0.5, min_samples=5)
labels_dbscan = dbscan.fit_predict(X_scaled)

# Оценка (если есть истинные метки) 
print(f"KMeans ARI: {adjusted_rand_score(y, labels_kmeans):.3f}")
print(f"KMeans Silhouette: {silhouette_score(X_scaled, labels_kmeans):.3f}")

```
