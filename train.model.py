import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

# CSV'yi oku
df = pd.read_csv('TurkishSMSCollection.csv', sep=';', encoding='utf-8')

print(df.head())
print(df.columns)

# Veri ve etiketleri ayır
X = df['Message']        # SMS metinleri
y = df['GroupText']      # "Spam" veya "Normal"

# Etiket dağılımını kontrol
print(y.value_counts())

# Eğitim ve test verisini ayır
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Pipeline oluştur
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1,2))),
    ('clf', MultinomialNB())
])

# Modeli eğit
pipeline.fit(X_train, y_train)

# Tahmin ve metrikler
y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Macro F1 Score:", f1_score(y_test, y_pred, average='macro'))

