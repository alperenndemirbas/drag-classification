# ML Project

Bu proje, **Python ve scikit-learn** kullanarak temel bir makine öğrenmesi sınıflandırma modeli geliştirmek için oluşturuldu.  
Amaç: Veri üzerinde ön işleme, model eğitme, değerlendirme ve sonuçları görselleştirme adımlarını öğrenmek.

---

## 🚀 Proje Yapısı
drag-classification
├─ data/ # Veri dosyaları (CSV vb.)
├─ src/ # Python kaynak kodları
├─ models/ # Kaydedilen modeller
├─ venv/ # Virtual environment
├─ .gitignore # Git için hariç tutulacak dosyalar
└─ README.md # Bu dosya

## 📦 Kurulum

1. Proje klasörünü klonla:
   ```bash
   git clone <repo-url>
   cd drag-classification

# Sanal ortamı oluştur ve aktif et
python3 -m venv venv
source venv/bin/activate

# Gerekli paketleri yükle
pip install -r requirements.txt

# Kullanılan Kütüphaneler

pandas

scikit-learn

