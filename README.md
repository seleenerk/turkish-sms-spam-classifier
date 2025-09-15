# Turkish SMS Spam Classifier

Bu proje, Türkçe SMS mesajlarını **Spam** veya **Normal** olarak sınıflandırmak için **TF-IDF** ve **Naive Bayes** yöntemlerini kullanır.

---

## Özellikler
- Türkçe SMS mesajlarını analiz eder.
- TF-IDF ile metinleri sayısal verilere dönüştürür.
- Multinomial Naive Bayes ile sınıflandırma yapar.
- Accuracy ve Macro F1 Score ile performans ölçümü sağlar.

---

## Gereksinimler
- Python 3.10+
- Pandas
- scikit-learn

Tüm bağımlılıkları yüklemek için:
```bash
pip install -r requirements.txt
```

Kurulum

Projeyi klonla:

```bash
git clone https://github.com/kullaniciadi/turkish-sms-spam-classifier.git
cd turkish-sms-spam-classifier
```

Virtual environment oluştur ve aktif et (opsiyonel ama önerilir):

```bash
python -m venv .venv
# Windows PowerShell
& .venv/Scripts/Activate.ps1
```

Gerekli paketleri yükle:

```bash
pip install -r requirements.txt
```

Kullanım

Eğitilmiş modeli çalıştırmak için:

```bash
python train.model.py
```

Çıktıda Accuracy ve Macro F1 Score görünecek.
