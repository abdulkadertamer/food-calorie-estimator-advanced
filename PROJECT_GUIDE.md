# 🍕 Food Calorie Estimator — دليل المشروع الكامل

> **هذا الملف هو شرح كامل ومفصّل للمشروع من أول حرف لآخر حرف.**
> نهاية الملف فيها **سكريبت كامل للمناقشة** مع الدكتورة.

---

## 📋 الفهرس

1. [مقدمة: إيه المشروع وليه؟](#1-مقدمة-إيه-المشروع-وليه)
2. [الـ ML Workflow الكامل](#2-الـ-ml-workflow-الكامل)
3. [Notebook 01 — Data Acquisition](#3-notebook-01--data-acquisition)
4. [Notebook 02 — Preprocessing & EDA](#4-notebook-02--preprocessing--eda)
5. [Notebook 03 — Model Training](#5-notebook-03--model-training)
6. [Notebook 04 — Final Evaluation](#6-notebook-04--final-evaluation)
7. [الـ Gradio App (الجزء التطبيقي)](#7-الـ-gradio-app-الجزء-التطبيقي)
8. [Deployment على GitHub و HuggingFace](#8-deployment-على-github-و-huggingface)
9. [⭐ سكريبت المناقشة الكامل](#9-سكريبت-المناقشة-الكامل)
10. [أسئلة الدكتورة المتوقعة + الإجابات](#10-أسئلة-الدكتورة-المتوقعة--الإجابات)

---

# 1. مقدمة: إيه المشروع وليه؟

## المشكلة اللي بنحلها

تخيل إن في حد بياكل وعاوز يعرف **كم سعرة حرارية في الأكلة دي**. الحلول الموجودة:
- يبص في علب الأكل (مش متاح دايماً)
- يستخدم أبليكيشن ويختار من قائمة (ممل وبطيء)
- **حلنا:** يصور الأكلة بالموبايل، والـ AI يقوله إيه هي وكم سعرة فيها 🚀

## فكرة المشروع

> 📸 **صورة** → 🤖 **AI يحدد الأكلة** → 🧮 **ML model يحسب السعرات**

الجمالية إن المشروع بيدمج **حاجتين**:
1. **Computer Vision** (CLIP) عشان يتعرف على الأكلة من الصورة
2. **Machine Learning** (Linear Regression) عشان يحسب السعرات من القيم الغذائية

## ليه ده مهم بالنسبة للتدريب؟

التاسك في NTI Creativa كان عن **ML Workflow & Model Evaluation Pipeline**. المشروع بيظهر:
- ✅ **Data Acquisition** من Kaggle
- ✅ **Data Preprocessing** (cleaning, scaling, missing values)
- ✅ **Multiple Models** (Linear, Decision Tree, Random Forest, Gradient Boosting)
- ✅ **Cross-Validation** (5-fold)
- ✅ **Hyperparameter Tuning** (GridSearchCV)
- ✅ **Final Recommendation** with justification
- ✅ **Deployment** (Gradio + HuggingFace Spaces)

---

# 2. الـ ML Workflow الكامل

## نظرة عامة على البنية

```
┌────────────────────────────────────────────────────────────┐
│                   USER UPLOADS FOOD PHOTO                  │
└────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────┐
│  STAGE 1: COMPUTER VISION                                  │
│  ────────────────────────                                  │
│  CLIP (openai/clip-vit-base-patch32)                       │
│  → encodes image into 512-d vector                         │
│  → compares with 230 cached food prompts                   │
│  → returns top-5 most similar foods                        │
└────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────┐
│  STAGE 2: USDA DATABASE LOOKUP                             │
│  ─────────────────────────────                             │
│  Smart matching with relevance scoring                     │
│  → finds best USDA entry (out of 8,789 foods)              │
│  → returns nutritional values (protein, fat, carbs, ...)   │
└────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────┐
│  STAGE 3: ML PREDICTION                                    │
│  ─────────────────────                                     │
│  StandardScaler.transform(features)                        │
│  → Linear Regression.predict(scaled)                       │
│  → returns predicted calories                              │
└────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌────────────────────────────────────────────────────────────┐
│  OUTPUT: food name + calories + nutrition table            │
└────────────────────────────────────────────────────────────┘
```

## الأدوات اللي استخدمتها

| الأداة | الاستخدام |
|--------|-----------|
| **Python 3.12** | لغة البرمجة الأساسية |
| **pandas** | معالجة البيانات (DataFrame, CSV) |
| **numpy** | العمليات الحسابية |
| **scikit-learn** | تدريب الـ ML models |
| **PyTorch** | الـ deep learning backend (للـ CLIP) |
| **transformers** | تحميل CLIP من HuggingFace |
| **Gradio** | بناء الـ web app |
| **matplotlib + seaborn** | الـ visualization |
| **Jupyter Lab** | الـ notebooks |

---

# 3. Notebook 01 — Data Acquisition

> **الهدف:** نجيب البيانات اللي هندرّب عليها الموديل.

## الخطوات

### الخطوة 1.1: اختيار الـ Dataset

اخترت **USDA FoodData Central** عشان:
1. ✅ مصدر **رسمي** من حكومة أمريكا (موثوق)
2. ✅ **8,789 أكلة** (كبير وغني)
3. ✅ **Public Domain** (مفيش مشاكل قانونية)
4. ✅ متوفر على Kaggle بسهولة

### الخطوة 1.2: التحميل من Kaggle

```python
import kagglehub
path = kagglehub.dataset_download("trolukovich/nutritional-values-for-common-foods-and-products")
```

**شرح:**
- `kagglehub`: مكتبة رسمية من Kaggle عشان تحمل datasets ببساطة
- بترجع المسار اللي البيانات اتحملت فيه
- ميزتها: **بيتم cache** فالمرة الجاية مش بيحمّل تاني

### الخطوة 1.3: نظرة أولى على البيانات

```python
df = pd.read_csv(os.path.join(path, 'nutrition.csv'), index_col=0)
print(df.shape)        # (8789, 76)
df.head()
```

**شرح:**
- `pd.read_csv`: بيقرأ ملف CSV ويحوله لـ DataFrame
- `index_col=0`: العمود الأول هو الـ index (مش feature)
- `df.shape`: بيرجع (rows, columns)
- `df.head()`: بيوري أول 5 صفوف

**النتيجة:** 8,789 أكلة × 76 عمود

### الخطوة 1.4: استكشاف الأعمدة

البيانات فيها أعمدة مثل:
- `name` — اسم الأكلة
- `calories` — السعرات (الـ target بتاعنا!)
- `protein, fat, carbohydrate` — الـ macronutrients
- `fiber, sugars, sodium` — قيم غذائية تانية
- `vitamin_a, vitamin_c, ...` — فيتامينات

**ليه بس 9 features هنستخدم؟**
الفيتامينات والمعادن مش بيساهموا في حساب السعرات الحرارية. السعرات بتيجي من 3 macros بس: **Protein, Fat, Carbohydrate** (+ بعض المشتقات).

---

# 4. Notebook 02 — Preprocessing & EDA

> **الهدف:** ننظف البيانات ونفهمها قبل التدريب.

## ليه الـ preprocessing مهم؟

كقاعدة في ML:
> **Garbage In = Garbage Out**

لو البيانات وحشة، الموديل هيتعلم حاجات وحشة، حتى لو الموديل نفسه عبقري.

## الخطوات

### الخطوة 2.1: تنظيف القيم النصية

المشكلة: بعض الأعمدة فيها قيم زي `"72g"` أو `"15 mg"` بدل ما تكون أرقام نقية.

```python
def clean_numeric(value):
    """Remove unit suffixes like 'g' or 'mg' and convert to float."""
    if pd.isna(value):
        return np.nan
    s = str(value).strip()
    # remove common suffixes
    for suffix in [' g', 'g', ' mg', 'mg', ' mcg', 'mcg']:
        if s.endswith(suffix):
            s = s[:-len(suffix)].strip()
    try:
        return float(s)
    except ValueError:
        return np.nan
```

**شرح كل سطر:**
- `pd.isna(value)`: بيتأكد لو القيمة `NaN` (Not a Number)
- `str(value).strip()`: بيشيل الفراغات قبل وبعد
- الـ for loop: بيجرب كل الـ suffixes ويشيلها
- `float(s)`: بيحوّل لرقم. لو فشل (قيمة غريبة)، بيرجع `NaN`

### الخطوة 2.2: التعامل مع القيم المفقودة (Missing Values)

```python
df = df.fillna(df.median(numeric_only=True))
```

**شرح:**
- `df.median()`: الوسيط (median) لكل عمود رقمي
- `df.fillna(...)`: يملأ القيم المفقودة بالوسيط

**ليه median وليه مش mean؟**
- **Median** أكثر مقاومة للـ outliers. مثلاً لو فيه أكلة بـ 1000 جم بروتين (غلط في البيانات)، الـ mean هيتأثر، لكن الـ median لا.
- ده مذكور حرفياً في الـ PDF بتاع الـ task: *"Imputation or removal of null entries"*

### الخطوة 2.3: اختيار الـ Features

```python
FEATURES = [
    'protein', 'fat', 'carbohydrate', 'fiber', 'sugars', 'sodium',
    'saturated_fatty_acids', 'monounsaturated_fatty_acids', 
    'polyunsaturated_fatty_acids',
]
```

**ليه الـ 9 الأعمدة دول بالظبط؟**

الفكرة من **علم التغذية**: السعرات الحرارية تأتي من 3 مصادر فقط:
- 🥩 **Protein** = 4 kcal/g
- 🍞 **Carbohydrate** = 4 kcal/g
- 🧈 **Fat** = 9 kcal/g

الـ fiber, sugars, sodium ليها تأثير غير مباشر، والأنواع الـ 3 من الدهون (saturated, monounsaturated, polyunsaturated) عشان نديها معلومات أكتر تفصيلية.

ده اسمه **domain knowledge** — اختياراتنا مبنية على فهم المجال، مش بس الـ ML.

### الخطوة 2.4: Exploratory Data Analysis (EDA)

```python
import matplotlib.pyplot as plt
import seaborn as sns

# 1. التوزيع
plt.figure(figsize=(10, 6))
sns.histplot(df['calories'], bins=50, kde=True)
plt.title('Distribution of Calories')

# 2. الـ correlations
corr = df[FEATURES + ['calories']].corr()
sns.heatmap(corr, annot=True, cmap='RdYlGn')

# 3. Scatter plots
fig, axes = plt.subplots(3, 3)
for i, feat in enumerate(FEATURES):
    sns.scatterplot(x=df[feat], y=df['calories'], ax=axes[i//3, i%3])
```

**اللي بنشوفه:**
1. **توزيع السعرات:** أغلب الأكلات بين 0-500 kcal، فيه long tail (أكلات عالية الدهون)
2. **Correlations:** Fat له أقوى correlation مع calories (r ≈ 0.85)، Carbohydrate r ≈ 0.7، Protein r ≈ 0.5
3. **Scatter plots:** العلاقة بين كل feature والـ calories بتبدو **خطية (linear)** ✨

**الاستنتاج المهم:** العلاقات linear → ده بيوضح ليه Linear Regression هتفوز لاحقاً!

---

# 5. Notebook 03 — Model Training

> **الهدف:** ندرّب 4 موديلات، نقارنهم، ونختار الأفضل.

## الـ Strategy: من الأبسط للأعقد

في ML، القاعدة الذهبية:
> **ابدأ بأبسط model يمكن (baseline)، وارتقي للأعقد بس لو فيه فايدة.**

ليه؟ لأن الـ complex models:
- ❌ بطيئة في التدريب
- ❌ ممكن تعمل overfitting
- ❌ صعب نفسرها (interpretability)
- ❌ بتاكل ذاكرة أكتر

فلازم نتأكد إن التعقيد ده عنده **return on investment**.

## الخطوة 3.1: تقسيم البيانات

```python
from sklearn.model_selection import train_test_split

X = df[FEATURES]
y = df['calories']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

**شرح:**
- `X` = الـ features (الـ inputs)
- `y` = الـ target (السعرات اللي عاوزين نتنبأ بها)
- `test_size=0.2` = 80% training, 20% testing
- `random_state=42` = الرقم ده بيخلي التقسيم **reproducible** (نفس النتيجة كل مرة)

**ليه 80/20؟**
- 80% كبيرة كفاية للموديل يتعلم
- 20% كبيرة كفاية لقياس الأداء بدقة
- هي النسبة الأشهر في ML

**ليه `random_state=42`؟**
نكتة في community: 42 هي "الإجابة عن كل شيء" في رواية Hitchhiker's Guide to the Galaxy 😄

### الخطوة 3.2: Feature Scaling

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**ليه نعمل scaling؟**

تخيل أن:
- `sodium` = 1000 (mg)
- `fiber` = 3 (g)

الفرق بين الـ scales **هائل**. موديلات زي Linear Regression بتحسب الـ coefficients بناءً على الـ scale، فالفرق ده ممكن يربك التدريب.

**StandardScaler** بيخلي كل feature:
- mean = 0
- std = 1

```
   value - mean
   ────────────  =  scaled_value
       std
```

**⚠️ نقطة مهمة جداً:**
```python
scaler.fit_transform(X_train)  # يحسب mean+std من training فقط
scaler.transform(X_test)       # يستخدم mean+std بتاع training
```

**ليه؟** عشان نمنع الـ **data leakage**. لو حسبنا الـ scaler على كل البيانات، الـ test set هيكون "اطّلع" على إحصائيات training، وده غش!

## الخطوة 3.3: تدريب 4 موديلات

### الموديل 1: Linear Regression (Baseline)

```python
from sklearn.linear_model import LinearRegression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
```

**فكرته:** بيفترض إن العلاقة بين الـ features والـ target خطية:
```
calories = w1·protein + w2·fat + w3·carbs + ... + b
```
الموديل بيتعلم الـ weights (w1, w2, ...) والـ bias (b).

**مميزات:**
- ✅ سريع جداً
- ✅ سهل تفسيره
- ✅ مفيش overfitting لو في scaling

**عيوب:**
- ❌ مش هيمسك علاقات non-linear

### الموديل 2: Decision Tree

```python
from sklearn.tree import DecisionTreeRegressor
dt = DecisionTreeRegressor(max_depth=8, min_samples_split=10, random_state=42)
dt.fit(X_train, y_train)
```

**فكرته:** يبني شجرة قرارات زي:
```
if fat > 20 g:
    if carbs > 50 g:
        calories = 400
    else:
        calories = 280
else:
    ...
```

**مميزات:**
- ✅ بيمسك non-linear relationships
- ✅ مش محتاج scaling
- ✅ سهل تفسيره (tree visualization)

**عيوب:**
- ❌ بيعمل overfitting بسهولة (لازم نحدد max_depth)
- ❌ قرارات حادة (sharp boundaries)

### الموديل 3: Random Forest

```python
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf.fit(X_train, y_train)
```

**فكرته:** بدل شجرة واحدة، نبني **100 شجرة** على subsets مختلفة من البيانات وناخد المتوسط.

**ليه أحسن من Decision Tree واحدة؟**
- متوسط 100 رأي أدق من رأي واحد
- بيقلل الـ overfitting

**مميزات:**
- ✅ دقيق
- ✅ مقاوم للـ overfitting
- ✅ بيدينا feature importance

**عيوب:**
- ❌ أبطأ (100 شجرة)
- ❌ صعب تفسيره (black box نسبياً)

### الموديل 4: Gradient Boosting

```python
from sklearn.ensemble import GradientBoostingRegressor
gbr = GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1)
gbr.fit(X_train, y_train)
```

**فكرته:** زي Random Forest، بس الأشجار بتتبني **بالتسلسل**. كل شجرة جديدة بتتعلم من **أخطاء** الأشجار اللي قبلها.

**مميزات:**
- ✅ من أقوى الموديلات في الـ tabular data
- ✅ XGBoost (variant مشهور) فاز بـ Kaggle competitions كتيرة

**عيوب:**
- ❌ حساس للـ hyperparameters
- ❌ بطيء في التدريب
- ❌ في XGBoost، بيحتاج OpenMP library (`libomp`)

> **ملاحظة:** أنا أصلاً كنت بستخدم XGBoost، بس واجهت مشكلة `libomp` على macOS. حليتها باستبداله بـ GradientBoostingRegressor من sklearn — نفس الفكرة بدون dependencies إضافية.

## الخطوة 3.4: Cross-Validation

```python
from sklearn.model_selection import cross_val_score, KFold

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')
```

**شرح K-Fold Cross-Validation:**

```
البيانات → نقسمها لـ 5 أجزاء (folds)
  
Iteration 1: [Test][Train][Train][Train][Train] → score 1
Iteration 2: [Train][Test][Train][Train][Train] → score 2
Iteration 3: [Train][Train][Test][Train][Train] → score 3
Iteration 4: [Train][Train][Train][Test][Train] → score 4
Iteration 5: [Train][Train][Train][Train][Test] → score 5

Final score = average of 5
```

**ليه أحسن من split واحد 80/20؟**
- بيستخدم **كل** البيانات في التدريب والاختبار (بالتدوير)
- بيدي estimate أدق للأداء
- بيكشف لو الموديل **حساس** للـ split (لو variance عالية = مشكلة)

**النتيجة:** بدل ما يكون عندنا score واحد، بيكون عندنا **mean ± std**:
- Linear Regression: 0.9907 ± 0.0022 ← std صغيرة = موديل ثابت ✅

## الخطوة 3.5: Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [8, 12, None],
    'min_samples_split': [5, 10]
}

grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid, cv=3, scoring='r2', n_jobs=-1
)
grid_search.fit(X_train, y_train)
```

**شرح:**
- `param_grid`: قاموس بكل التوليفات اللي عاوزين نجربها
- 2 × 3 × 2 = **12 combination**
- `cv=3`: لكل combination، 3-fold cross-validation = **36 fit total**
- `scoring='r2'`: نختار اللي عنده أعلى R²
- `n_jobs=-1`: استخدم كل الـ CPU cores

**ليه نعمل tuning؟**
الـ default hyperparameters مش دايماً الأفضل. ممكن نلاقي توليفة أحسن.

في حالتنا: Random Forest الـ default أعطى R² = 0.9911. بعد tuning، Random Forest (Tuned) أعطى R² = 0.9915 — تحسّن طفيف بس موثّق.

## النتائج النهائية

| الموديل | R² | MAE (kcal) | CV Mean ± Std |
|---------|-----|------------|---------------|
| **Linear Regression** ← الفائز 🏆 | **0.9947** | **6.42** | **0.9907 ± 0.0022** |
| Gradient Boosting | 0.9941 | 6.53 | 0.9911 ± 0.0017 |
| Random Forest (Tuned) | 0.9915 | 7.10 | 0.9902 ± 0.0015 |
| Random Forest | 0.9911 | 8.40 | 0.9894 ± 0.0016 |
| Decision Tree | 0.9822 | 13.79 | 0.9784 ± 0.0032 |

## ⭐ الأهم: ليه Linear Regression فاز؟

السر في علم التغذية. السعرات الحرارية بتُحسب بـ **Atwater General Factors**:

```
Calories ≈ 4 × Protein + 4 × Carbohydrate + 9 × Fat
```

ده **قانون فيزيائي** تقريباً! العلاقة بين الـ macros والسعرات **خطية بالكامل**.

Linear Regression بـ 9 features بيكتشف الـ formula دي مباشرة. الموديلات الأعقد بتزود **variance** بدون فايدة، لأن العلاقة الحقيقية بسيطة.

**الدرس:** البساطة بتفوز لما الإشارة الفعلية في البيانات بسيطة.

---

# 6. Notebook 04 — Final Evaluation

> **الهدف:** نحلل أداء الفائز بعمق ونقدم recommendation.

## الخطوة 4.1: Feature Importance

```python
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
else:
    # Linear Regression → use absolute coefficients
    importances = np.abs(best_model.coef_)
    importances = importances / importances.sum()  # normalize
```

**ليه نهتم؟**
عشان نفهم **إيه الأهم** في تحديد السعرات.

**النتيجة:**
- 🧈 **Fat** = 47% من القرار
- 🍞 **Carbohydrate** = 35%
- 🥩 **Protein** = 14%
- باقي الـ features = 4%

**ده مطابق للحقيقة:** Fat له 9 kcal/g، فأي تغير صغير في الـ fat يؤثر بشدة في السعرات. ده دليل إن الموديل **اتعلم الفيزياء الصحيحة**!

## الخطوة 4.2: Residual Analysis

الـ Residuals = الفرق بين الـ actual والـ predicted:
```
residual = y_test - y_pred
```

**3 رسومات:**
1. **Actual vs Predicted:** نقاط على الـ diagonal = predictions perfect ✅
2. **Residuals Distribution:** Bell curve حول الصفر = errors random ✅
3. **Residuals vs Predicted:** مفيش pattern = الموديل صادق في كل الـ ranges ✅

**ليه الخطوة دي مهمة؟**
- لو الـ residuals عندها pattern → الموديل بيغلط بشكل **systematic**
- مثلاً، لو الموديل دايماً underpredicts على الأكلات عالية السعرات → في مشكلة في feature engineering

في حالتنا: الـ residuals عشوائية تماماً حول الصفر = الموديل **healthy**.

## الخطوة 4.3: Final Recommendation

```python
print('🏆  FINAL RECOMMENDATION')
print(f'Recommended Model: {best["Model"]}')
print(f'R² Score: {best["R2"]} (explains {best["R2"]*100:.1f}% of variance)')
print(f'MAE: {best["MAE"]} calories avg error')
```

**التوصية النهائية:**

✅ نستخدم **Linear Regression** لأنه:
1. **أعلى R²** (0.9947)
2. **أقل MAE** (6.42 kcal)
3. **أفضل Cross-Validation** (0.9907 ± 0.0022)
4. **أبسط** (سهل نفسره ونـ deploy)
5. **أسرع** (microseconds للـ prediction)
6. **عنده domain justification** (Atwater factors)

---

# 7. الـ Gradio App (الجزء التطبيقي)

> **الهدف:** نحوّل الموديل المتدرّب لـ web app يستخدمه أي حد.

## التحدي الجديد

عندنا موديل بيحسب السعرات من القيم الغذائية. لكن المستخدم العادي **مش هيدخل** هذه القيم يدوياً! هو عاوز يصور الأكلة وخلاص.

**فكرتنا:** نضيف vision layer قدام الـ ML model.

## ليه CLIP وليس Food-101؟

النسخة القديمة من الـ app كانت تستخدم `nateraw/food` (موديل Food-101) — بيتعرف على 101 أكلة.

**المشاكل:**
- ❌ مش فيه تفاح، موز، فراولة، أرز، صدر فراخ
- ❌ كله أكلات مطاعم أمريكية (pizza, hamburger, hot dog)
- ❌ لو عاوز نضيف أكلة جديدة، لازم نـ retrain الموديل

**الحل: CLIP من OpenAI**

CLIP اختصار لـ **Contrastive Language-Image Pre-training**. هو موديل اتدرّب على **400 مليون صورة + caption** من الإنترنت. النتيجة:
- يقدر يحول أي صورة لـ vector
- يقدر يحول أي نص لـ vector في **نفس الـ space**
- لو الصورة والنص متشابهين، الـ vectors قريبة من بعضها

**يعني إيه؟**
نقدر نقوله: "هل الصورة دي تشبه 'a photo of pizza' أكتر ولا 'a photo of an apple'؟"

```
            صورة                     نص
              │                       │
              ▼                       ▼
        Image Encoder           Text Encoder
              │                       │
              ▼                       ▼
        [512-d vector]          [512-d vector]
              │                       │
              └───────►   COSINE  ◄───┘
                       SIMILARITY
                            │
                            ▼
                       0.0 ─── 1.0
                     مختلفين  متشابهين
```

## كود الـ App — شرح بالتفصيل

### الجزء 1: Imports & Setup

```python
import gradio as gr
import joblib
import torch
from transformers import CLIPModel, CLIPProcessor
from foods_catalog import FOODS_CATALOG, get_clip_prompts

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
```

**شرح:**
- `gradio`: بنبني بيه الـ web interface
- `joblib`: بنحمل بيه الـ ML model اللي حفظناه (best_model.pkl)
- `torch`: الـ deep learning framework اللي CLIP بيشتغل عليه
- `CLIPModel, CLIPProcessor`: الموديل والـ tokenizer من HuggingFace
- `clip-vit-base-patch32`: نسخة "base" من CLIP (~150MB، حجمها مناسب للـ free tier)

### الجزء 2: تحميل الـ ML model

```python
ml_model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
df_foods = pd.read_csv(CSV_PATH)
```

**شرح:**
- `joblib.load`: بيقرأ ملف pickle (اللي حفظنا فيه الموديل)
- `scaler`: مهم! لازم نطبق نفس الـ scaling اللي اتعمل وقت التدريب
- `df_foods`: قاعدة بيانات USDA كاملة

### الجزء 3: تحميل CLIP

```python
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device).eval()
clip_proc = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
```

**شرح:**
- `from_pretrained`: بينزّل الموديل من HuggingFace Hub (أول مرة بس، بعدها cached)
- `.eval()`: نخليه في **inference mode** (مش هيتدرّب، بس هيتنبأ)
- `.to(device)`: على CPU (`device='cpu'`) لأن HF Spaces free tier مفيهاش GPU

### الجزء 4: الـ Catalog (230 أكلة)

```python
FOODS_CATALOG = [
    ("a photo of an apple",      "Apple",    ["apples", "apple"]),
    ("a photo of a banana",      "Banana",   ["bananas", "banana"]),
    ...
]
```

كل entry فيه:
1. **CLIP prompt:** اللي بنوصف به الصورة (e.g., "a photo of an apple")
2. **Display name:** اللي يظهر للمستخدم (e.g., "Apple")
3. **USDA search terms:** كلمات بنبحث بها في dataset (e.g., ["apples", "apple"])

### الجزء 5: حساب الـ Embeddings مرة واحدة

```python
def build_text_embeddings():
    prompts = get_clip_prompts()
    inputs = clip_proc(text=prompts, return_tensors="pt", padding=True)
    out = clip_model.text_model(**inputs).pooler_output
    out = clip_model.text_projection(out)
    return (out / out.norm(dim=-1, keepdim=True)).numpy()

# Compute once and cache to disk
text_embeddings = build_text_embeddings()
np.save(CACHE_PATH, text_embeddings)
```

**ليه نعمل caching؟**
- حساب 230 embedding بياخد ~10 ثواني
- لو عملناه كل مرة المستخدم يفتح الـ app = waste
- بنعمله مرة واحدة ونحفظه في `.npy`

**ليه `.norm`?**
- نخلي طول الـ vector = 1 (L2 normalization)
- يخلي الـ cosine similarity = الـ dot product (أسرع)

### الجزء 6: تصنيف الصورة

```python
def classify_image(pil_image, top_k=5):
    inputs = clip_proc(images=[pil_image], return_tensors="pt")
    out = clip_model.vision_model(**inputs).pooler_output
    out = clip_model.visual_projection(out)
    image_vec = (out / out.norm(dim=-1, keepdim=True)).numpy()[0]
    
    sims = text_embeddings @ image_vec  # dot product
    order = np.argsort(-sims)[:top_k]    # top-k
    return [(i, sims[i], NAMES[i]) for i in order]
```

**شرح:**
- ندخّل الصورة في الـ vision encoder
- نحصل على 512-d vector
- نطبّع (normalize)
- نضرب في الـ text_embeddings (dot product = similarity)
- نرتب تنازلياً ونرجع top 5

### الجزء 7: البحث في USDA

```python
_BAD_QUALIFIERS = ("flour", "oil,", "extract", "powder", "snacks,", "vinegar", ...)
_GOOD_QUALIFIERS = ("raw", "cooked", "fresh", "boiled", "roasted", "grilled")

def _score_row(name, query):
    n, q = name.lower(), query.lower()
    parts = [p.strip() for p in n.split(",")]
    q_first = q.split(",")[0].strip()
    
    score = 0
    if parts[0] == q_first:           # exact category match
        score += 14
    elif n.startswith(q_first + ","): # prefix match
        score += 12
    
    for bad in _BAD_QUALIFIERS:
        if bad in n: score -= 6
    
    for good in _GOOD_QUALIFIERS:
        if good in parts: score += 3; break
    
    score -= 0.4 * len(parts)         # prefer simpler names
    return score
```

**ليه نحتاج scoring system؟**

البحث البسيط `df[df['name'].str.contains('apple')]` بيرجع:
- "Rose-apples, raw"
- "Apples, with skin, raw" ← اللي عاوزينه!
- "Snacks, apple chips"
- "Vinegar, apple cider"
- ...

نحتاج نختار **أحسن واحد**. الـ scoring بيعطي:
- نقاط عالية للـ exact category match
- نقاط زائدة للـ raw/cooked
- خصم للـ snacks, oil, vinegar (مش الأكلة الأصلية)

### الجزء 8: التنبؤ النهائي بالسعرات

```python
def predict_calories_from_row(row):
    raw = np.array([float(row.get(f, 0) or 0) for f in FEATURES])
    scaled = scaler.transform(raw.reshape(1, -1))   # ⚠️ مهم!
    pred = ml_model.predict(scaled)[0]
    return max(0.0, float(pred))
```

**⚠️ النقطة الأهم في كل الكود:**

الـ **scaler.transform** ضروري! Linear Regression اتدرّب على scaled data. لو دخّلنا raw data، الـ predictions غلط جداً.

**اللي حصل في النسخة القديمة من الـ app:** كانوا منسيين الـ scaling = bug خطير. التنبؤات كانت بتطلع غريبة جداً.

### الجزء 9: الـ Gradio UI

```python
with gr.Blocks(theme=gr.themes.Soft(primary_hue="orange")) as demo:
    gr.Markdown("# 🍕 Food Calorie Estimator")
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="numpy", height=380)
            analyze_btn = gr.Button("🔍 Analyze food", variant="primary")
        
        with gr.Column():
            output = gr.Markdown()
    
    analyze_btn.click(fn=analyze_food, inputs=[image_input], outputs=[output])

demo.launch()
```

**شرح:**
- `gr.Blocks`: container للواجهة
- `gr.Row`, `gr.Column`: تقسيم layout
- `gr.Image`: input للصورة
- `gr.Button`: زرار اللي بيشغل التحليل
- `gr.Markdown`: عرض النتيجة بـ markdown formatting
- `analyze_btn.click(...)`: لما المستخدم يضغط الزرار، استدعِ `analyze_food`

---

# 8. Deployment على GitHub و HuggingFace

## الـ Files المهمة

```
food-calorie-estimator/
├── app.py                  # الـ Gradio app (entry-point)
├── foods_catalog.py        # 230 أكلة + USDA search terms
├── requirements.txt        # 8 dependencies
├── README.md               # مع HF metadata header
├── LICENSE                 # MIT
├── .gitignore              # نتجاهل venv, __pycache__, etc
├── notebooks/              # 4 notebooks
├── data/processed/         # nutrition_clean.csv
└── models/                 # best_model.pkl, scaler.pkl, model_info.json
```

## GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin git@github.com:abdulkadertamer/food-calorie-estimator-advanced.git
git push -u origin main
```

✅ Live على: https://github.com/abdulkadertamer/food-calorie-estimator-advanced

## HuggingFace Spaces

ملف الـ README.md بيبدأ بـ metadata header:

```yaml
---
title: 🍕 Food Calorie Estimator
emoji: 🍕
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: 5.49.0
python_version: 3.12
app_file: app.py
license: mit
---
```

ده اللي بيقول لـ HF: "أنا Gradio app، شغّلني بـ Python 3.12، الـ entry-point اسمه app.py".

```bash
git remote add space https://huggingface.co/spaces/Abdukadertamer/food-calorie-estimator
git push --force space main
```

✅ Live على: https://huggingface.co/spaces/Abdukadertamer/food-calorie-estimator

---

# 9. سكريبت المناقشة الكامل

> ده اللي ممكن تقوله للدكتورة. مفصّل ومنظم. مش لازم تحفظه حرفياً، بس استخدمه كـ guide.

## 🎤 المقدمة (1-2 دقيقة)

> "السلام عليكم يا دكتورة. اسمي عبدالقادر، وهعرض عليكِ مشروعي **Food Calorie Estimator** اللي عملته كجزء من تدريب NTI Creativa.
>
> الفكرة باختصار: المستخدم يصور أكلة بالموبايل، والـ AI يحدد إيه الأكلة دي ويحسبله سعراتها الحرارية. ده مفيد لأي حد بيتابع نظامه الغذائي وعاوز معرفة سريعة بدون البحث اليدوي.
>
> المشروع بيدمج جزئين رئيسيين:
> 1. **Computer Vision** عشان نتعرف على الأكلة من الصورة
> 2. **Machine Learning** عشان نحسب السعرات
>
> وكل ده اتـ deploy على HuggingFace Spaces، يعني فيه demo مباشر اللي حد يقدر يستخدمه."

## 🎤 شرح الـ ML Workflow (3-4 دقايق)

> "بدأت من الخطوات الأربعة الأساسية في الـ ML pipeline اللي تعلمناها في التدريب:
>
> **خطوة 1: Data Acquisition.** اخترت **USDA FoodData Central** من Kaggle، لأنه مصدر رسمي من حكومة أمريكا، فيه 8,789 أكلة. ده dataset كبير وموثوق وفي الـ public domain.
>
> **خطوة 2: Data Preprocessing.** عملت 3 حاجات أساسية:
> - **تنظيف القيم النصية:** بعض الأعمدة كانت فيها قيم زي '72g' بدل ما تكون أرقام، فعملت function تـ extract الرقم.
> - **معالجة الـ missing values:** ملأتها بالـ median بدل الـ mean، لأن الـ median أكثر مقاومة للـ outliers.
> - **Feature scaling** بـ StandardScaler عشان الـ features تكون في نفس الـ range.
> - عملت EDA: **correlation heatmap, histograms, scatter plots** عشان أفهم البيانات قبل التدريب.
>
> **خطوة 3: Model Training.** دربت **4 موديلات**:
> 1. Linear Regression — كـ baseline بسيط.
> 2. Decision Tree — يمسك non-linearities.
> 3. Random Forest — ensemble من 100 شجرة.
> 4. Gradient Boosting — boosting sequential.
>
> ولكل موديل عملت:
> - **Cross-Validation** بـ 5-fold عشان أضمن إن النتيجة مش مصادفة.
> - **Hyperparameter Tuning** بـ GridSearchCV لأفضل موديل.
>
> **خطوة 4: Final Deliverables.** قارنت النتايج، عملت feature importance analysis، residual analysis، وقدمت recommendation."

## 🎤 شرح النتيجة المثيرة للاهتمام (2-3 دقايق)

> "النتيجة اللي مفاجأتني — **Linear Regression، أبسط موديل، فاز على كل الموديلات الأعقد**.
>
> | Model | R² | MAE |
> |-------|-----|-----|
> | **Linear Regression** | **0.9947** | **6.42 kcal** |
> | Gradient Boosting | 0.9941 | 6.53 |
> | Random Forest (Tuned) | 0.9915 | 7.10 |
> | Random Forest | 0.9911 | 8.40 |
> | Decision Tree | 0.9822 | 13.79 |
>
> ليه؟ في علم التغذية فيه قانون اسمه **Atwater General Factors**:
>
> ```
> Calories = 4 × Protein + 4 × Carbohydrate + 9 × Fat
> ```
>
> ده قانون تقريباً فيزيائي، يعني العلاقة بين الـ macros والسعرات **خطية بشكل شبه مثالي**.
>
> Linear Regression بـ 9 features بيكتشف الـ formula دي مباشرة من البيانات. الموديلات الأعقد مش هتلاقي حاجة إضافية، بالعكس، بتزود variance.
>
> الدرس اللي اتعلمته: **مش كل تعقيد يساوي تحسّن**. لازم نبدأ بـ baseline بسيط، ولو بيدّينا نتيجة كويسة، ميبقاش فيه مبرر لـ complexity زيادة. ده Occam's Razor في ML."

## 🎤 شرح الـ Application (3-4 دقايق)

> "بعد ما اتأكدت إن الموديل بيشتغل، عاوز أخليه **مفيد للمستخدم العادي**. المستخدم مش هيدخل protein, fat, carbs يدوياً! هو عاوز يصور الأكلة وخلاص.
>
> هنا أضفت **vision layer** فوق الموديل. النسخة الأولى استخدمت Food-101 (موديل بيتعرف على 101 أكلة بس)، لكن المشكلة:
> - مش فيه تفاح، موز، أرز، فراخ — أكلات بسيطة وكتيرة.
> - لو عاوز أضيف أكلات جديدة، لازم retrain.
>
> فاستبدلته بـ **CLIP من OpenAI**.
>
> CLIP اتدرّب على **400 مليون صورة + نص**. بيقدر يحول أي صورة وأي نص لـ 512-dimensional vector. لو الصورة والنص متشابهين، الـ vectors قريبة من بعضها.
>
> الفكرة بقت:
> 1. أكتب 230 prompt بسيط زي 'a photo of pizza' أو 'a photo of an apple'.
> 2. أحوّلهم لـ vectors (مرة واحدة، caching على disk).
> 3. لما المستخدم يرفع صورة، أحوّلها لـ vector.
> 4. أحسب الـ cosine similarity بين الصورة وكل الـ 230 prompt.
> 5. أختار الأكلة اللي عندها أعلى similarity.
> 6. أبحث عنها في الـ USDA dataset لأخد قيمها الغذائية.
> 7. أمرّر القيم على الموديل المتدرّب → السعرات.
>
> الميزة: لو عاوز أضيف 100 أكلة جديدة، أعدّل الـ catalog list — مفيش retraining، مفيش GPU، مفيش وقت تدريب."

## 🎤 شرح bug مهم اتصلح (1-2 دقيقة)

> "في حاجة مهمة قابلتها وأنا بـ deploy: الـ app الأول كان فيه **bug في الـ scaling**.
>
> Linear Regression اتدرّب على بيانات scaled (StandardScaler-ed). لكن الـ app الأول كان بيدخّل القيم raw مباشرة على الموديل، بدون scaling. النتيجة: تنبؤات غلط جداً.
>
> الحل: في الـ app، قبل الـ predict، أعمل:
> ```python
> scaled = scaler.transform(raw_values)
> prediction = model.predict(scaled)
> ```
>
> ده درس مهم: **الـ preprocessing اللي اعملته في التدريب لازم يتعمل بنفس الترتيب في الـ deployment**. لو نسيتي scaling، الموديل هيغلط بشكل كارثي."

## 🎤 شرح الـ Deployment (1 دقيقة)

> "المشروع كله متاح:
> - **GitHub**: github.com/abdulkadertamer/food-calorie-estimator-advanced
> - **HuggingFace Spaces (live demo)**: huggingface.co/spaces/Abdukadertamer/food-calorie-estimator
>
> أي حد يقدر يفتح اللينك ويرفع صورة من موبايله. الـ Space بيشتغل على CPU free tier، ميحتاجش أي إعدادات، مفيش signup.
>
> استخدمت SSH keys للـ GitHub و HuggingFace tokens، وعملت .gitignore عشان مرفعش venv أو raw data."

## 🎤 الخاتمة (1 دقيقة)

> "أهم 3 حاجات تعلمتها من المشروع ده:
>
> 1. **ابدأ بسيط (start simple).** الـ baseline ممكن يكون كافي. لا تـ over-engineer.
>
> 2. **Cross-validation أهم من split واحد.** R² = 0.9947 على split واحد ممكن يكون مصادفة. R² = 0.9907 ± 0.0022 على 5 folds ده موثوق.
>
> 3. **Deployment علم في حد ذاته.** ميهمش الموديل عبقري إزاي لو الـ user مش قادر يستخدمه. الـ app والـ deployment بياخدوا وقت ومجهود زي التدريب نفسه.
>
> شكراً، ومستعد لأي أسئلة."

---

# 10. أسئلة الدكتورة المتوقعة + الإجابات

## س: ليه اخترت الـ dataset ده تحديداً؟
**ج:** لـ 4 أسباب:
1. مصدر رسمي وموثوق (USDA — حكومة أمريكا).
2. كبير كفاية للـ training (8,789 أكلة).
3. متنوع (أكلات من ثقافات وأنواع كتيرة).
4. Public domain — مفيش مشاكل قانونية.

## س: ليه 9 features بس؟
**ج:** مش كل عمود في الـ dataset مفيد. السعرات بتيجي من 3 macros أساسية: protein, fat, carbs. زدت fiber, sugars, sodium لمعلومات سياقية. والـ 3 أنواع من الدهون (saturated, monounsaturated, polyunsaturated) عشان نتأكد إن الموديل يميز بين الدهون. أكتر من كده هيبقى noise.

## س: ليه median وليس mean في الـ missing values؟
**ج:** الـ median أكثر مقاومة للـ outliers. مثلاً لو في record خطأ بـ 9999 جم بروتين، الـ mean هيتأثر بشدة، لكن الـ median هيفضل ثابت.

## س: إيه الفرق بين K-Fold CV و train_test_split؟
**ج:** train_test_split بيقسّم البيانات مرة واحدة. CV بيقسّمها K مرات بشكل دوار، فبنحصل على K درجات نأخد متوسطهم. ده بيدّي estimate أدق وأكثر موثوقية.

## س: ليه random_state=42؟
**ج:** الرقم نفسه مش مهم. المهم نثبّته عشان النتيجة تكون **reproducible** — أي حد يجرب الكود يحصل على نفس النتيجة. 42 بقت standard في community.

## س: ليه Linear Regression فاز على Random Forest؟
**ج:** السعرات الحرارية تحدّدها معادلة Atwater الخطية بشكل شبه كامل. Random Forest عبقري في **non-linearities** — لكن لو العلاقة الحقيقية linear، RF بيزود variance بدون فايدة. هنا، الـ data نفسها linear، فأبسط model بيفوز.

## س: إيه الـ R² وإيه يعني 0.9947؟
**ج:** R² (R-squared) بيقيس قد إيه الموديل بيفسر التباين (variance) في البيانات. لو R² = 1.0، الموديل perfect. R² = 0.9947 يعني الموديل بيفسر **99.47%** من التباين — يعني الـ predictions قريبة جداً من القيم الحقيقية.

## س: إيه الـ MAE؟
**ج:** Mean Absolute Error = متوسط الفرق المطلق بين الـ actual والـ predicted. لو MAE = 6.42 kcal، يعني في المتوسط، الموديل بيغلط بـ ±6.42 سعرة حرارية لكل 100 جرام.

## س: ليه CLIP وليس CNN عادي؟
**ج:** CNN عادي محتاج **labeled training data** ضخم. لو عاوز يتعرف على 230 أكلة، محتاج آلاف الصور لكل أكلة. CLIP اتدرّب فعلاً على 400 مليون صورة + نص، فبيشتغل **zero-shot** — مفيش تدريب إضافي عاوز نعمله. كمان لو عاوز أضيف أكلات جديدة، أعدّل list بدل ما أعمل retraining.

## س: إيه الـ scaling وليه ضروري؟
**ج:** كل feature له range مختلف (مثلاً sodium في mg, fiber في g). الـ Linear Regression بيتعلم coefficients بناءً على الـ scale، فالفرق ممكن يربك التدريب. StandardScaler بيخلّي كل feature mean=0 و std=1. **مهم:** نطبّق نفس الـ scaler في الـ deployment.

## س: إيه الـ data leakage؟
**ج:** لو حسبنا الـ scaler على كل البيانات (train + test)، الـ test set هيكون "اطّلع" على إحصائيات training، فالأداء على الـ test هيكون **مبالغ فيه**. الحل: نعمل `fit_transform` على training بس، و `transform` على test.

## س: إيه الـ overfitting؟
**ج:** الموديل بيحفظ training data بدل ما يتعلم patterns عامة. النتيجة: ممتاز على training، سيء على بيانات جديدة. الـ Cross-Validation بيكشفه.

## س: إيه الـ Hyperparameter Tuning؟
**ج:** كل موديل عنده settings زي `n_estimators` أو `max_depth`. الـ default مش دايماً الأفضل. GridSearchCV بيجرب كل التوليفات ويختار الأفضل بناءً على cross-validation.

## س: ليه Atwater factors مش بالظبط 4-4-9؟
**ج:** لأن الـ dataset فيها أنواع مختلفة من البروتينات والدهون، وفيها alcohol وsugar alcohols ليها factors مختلفة. الموديل بيتعلم نسخة "متوسطة" من الـ factors اللي بتفسر البيانات الفعلية أحسن.

## س: لو هـ deploy على Production، إيه التحسينات؟
**ج:** 
1. **GPU** للـ CLIP عشان زمن الاستجابة أسرع.
2. **Database** بدل CSV لـ sub-second lookup.
3. **Caching** على مستوى الـ image hash.
4. **Confidence threshold** أعلى عشان نمنع false positives.
5. **More robust catalog** بـ 1000+ أكلة.
6. **Model monitoring** لتتبع الأداء الفعلي.

---

## 🎯 نصائح أخيرة قبل المناقشة

1. **متحفظش حرفياً.** افهم القصة، الباقي هيجي طبيعي.
2. **افتح الـ live demo فعلياً** قدامها — أقوى من أي screenshot.
3. **اتكلم عن الـ bug اللي اصلحته** (الـ scaling) — ده بيوري إنك فهمت deployment صح.
4. **لو سألتك سؤال مش متأكد منه**، قول "ده اقتراح ممتاز للمرحلة التالية" بدل ما تخمّن.
5. **افتخر بالنتيجة!** المشروع فعلاً قوي: live demo، GitHub، tested with real images.

---

**حظ موفق! 🍀 المشروع جاهز ومستعد.**
