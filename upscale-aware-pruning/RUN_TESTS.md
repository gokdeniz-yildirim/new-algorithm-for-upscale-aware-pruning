# TEST ÇALIŞTIRMA KILAVUZU
## UPSCALE-Aware Pruning Test Suite

---

## 🚀 HIZLI BAŞLANGIÇ

### 1. Virtual Environment'ı Aktif Edin
```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning
source venv/bin/activate
```

### 2. Tüm Testleri Çalıştırın
```bash
# Basit çalıştırma
pytest

# Detaylı çıktı ile
pytest -v

# Coverage raporu ile
pytest --cov=src --cov-report=term-missing
```

---

## 📋 VALIDATION SCRIPTLERI

### 1. MASTER VALIDATION (Tüm Fazları Çalıştırır)
```bash
# Tam validation - tüm fazlar
python validate_implementation.py

# Hızlı validation - kritik testler
python validate_implementation.py --quick

# Detaylı çıktı ile
python validate_implementation.py --verbose
```

### 2. Kurulum Doğrulama
```bash
# Tüm paketlerin kurulu olduğunu kontrol et
python verify_installation.py
```

### 3. UPSCALE Doğrulama
```bash
# UPSCALE kurulumunu kontrol et
python validation/verify_upscale_installation.py
```

### 4. Matematik Doğrulama
```bash
# Proxy loss formülasyonu
python validation/verify_proxy_loss.py

# Saliency formülasyonu
python validation/verify_saliency.py

# Variance formülü kanıtı
python validation/justify_variance_formula.py
```

### 5. Baseline Doğrulama
```bash
# LAMP, FPGM, HRank implementasyonları
python validation/verify_baselines.py
```

---

## 🧪 PYTEST KOMUTLARI

### Temel Komutlar
```bash
# Tüm testleri çalıştır
pytest

# Belirli bir dizini test et
pytest tests/

# Belirli bir dosyayı test et
pytest tests/test_saliency_variance_fix.py

# Belirli bir test fonksiyonunu çalıştır
pytest tests/test_saliency_variance_fix.py::TestSharingQualityFix::test_variance_ordering
```

### Coverage ile Çalıştırma
```bash
# Coverage raporu göster
pytest --cov=src

# Detaylı coverage (hangi satırlar test edilmemiş)
pytest --cov=src --cov-report=term-missing

# HTML coverage raporu oluştur
pytest --cov=src --cov-report=html
# Rapor: htmlcov/index.html dosyasında

# Minimum coverage gereksinimi (95%)
pytest --cov=src --cov-fail-under=95
```

### GPU/CPU Test Seçenekleri
```bash
# Sadece CPU testleri
pytest -m "not gpu_required"

# GPU testlerini dahil et (GPU varsa)
pytest --gpu

# Belirli device'da test
pytest --device=cuda
pytest --device=cpu
```

### Verbose ve Debug Seçenekleri
```bash
# Detaylı çıktı
pytest -v

# Çok detaylı çıktı
pytest -vv

# İlk hatada dur
pytest -x

# Print çıktılarını göster
pytest -s

# Hata detaylarını göster
pytest --tb=long
```

---

## 🎯 ÖZEL TEST SENARYOLARI

### 1. Variance Fix Testleri
```bash
# Sadece variance fix testleri
pytest tests/test_saliency_variance_fix.py -v

# Variance analizi çalıştır
python validation/analyze_variance_issue.py
```

### 2. Device Compatibility Testleri
```bash
# Device mismatch analizi
python validation/analyze_device_issue.py

# Parametrized device testleri
pytest -k "device" -v
```

### 3. End-to-End Testler
```bash
# Tam pipeline testi
pytest tests/ -k "end_to_end" -v

# Performance testleri
pytest tests/ -k "performance" -v
```

### 4. Memory ve Performance Testleri
```bash
# Memory kullanımı testleri
pytest tests/ -k "memory" -v

# Benchmark testleri
pytest tests/ -m benchmark -v
```

---

## 📊 TEST SONUÇLARINI YORUMLAMA

### Başarılı Test Çıktısı
```
===================== test session starts =====================
collected 30 items

tests/test_proxy_loss.py::test_basic ............ [7/30]  ✓
tests/test_saliency.py::test_variance ....... [6/30]     ✓
tests/test_upscale.py::test_compliance .... [4/30]        ✓
tests/test_baselines.py::test_lamp ... [3/30]             ✓
tests/test_scenarios.py::test_e2e ........ [8/30]         ✓

================== 30 passed in 45.23s ==================
```

### Coverage Raporu
```
Name                          Stmts   Miss  Cover
-------------------------------------------------
src/upscale_aware/proxy_loss    145      7    95%
src/upscale_aware/saliency      187      9    95%
src/upscale_aware/pruning       203     11    95%
-------------------------------------------------
TOTAL                           763     39    95%
```

---

## 🔧 SORUN GİDERME

### 1. ImportError Hatası
```bash
# PYTHONPATH'i ayarla
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Veya setup.py ile kur
pip install -e .
```

### 2. CUDA Bulunamadı
```bash
# CPU-only testleri çalıştır
pytest -m "not gpu_required"

# CUDA durumunu kontrol et
python -c "import torch; print(torch.cuda.is_available())"
```

### 3. Memory Hatası
```bash
# Batch size'ı azalt
pytest --batch-size=16

# Paralel test sayısını azalt
pytest -n 1
```

### 4. Test Timeout
```bash
# Timeout süresini artır
pytest --timeout=300
```

---

## 📝 HIZLI TEST KOMUTLARI

```bash
# En hızlı: Sadece kritik testler
pytest tests/ -k "critical" --maxfail=1

# Orta: Coverage ile
pytest --cov=src --cov-fail-under=90

# Tam: Tüm testler + validation
python validate_implementation.py && pytest --cov=src --cov-report=html
```

---

## 🏆 TEST ONAY KRİTERLERİ

Deneyler başlatmadan önce bu testlerin GEÇMESİ gerekir:

### ✅ Zorunlu Testler
```bash
# 1. Kurulum doğrulama
python verify_installation.py
# Beklenen: "All packages installed successfully!"

# 2. Matematik doğrulama
python validation/verify_proxy_loss.py
# Beklenen: "All 7 tests passed"

# 3. Saliency doğrulama
python validation/verify_saliency.py
# Beklenen: "All 6 tests passed"

# 4. UPSCALE uyumluluk
python validation/verify_upscale_compliance.py
# Beklenen: "All 4 tests passed"

# 5. Master validation
python validate_implementation.py
# Beklenen: "ALL PHASES PASSED"
```

### 📊 Minimum Gereksinimler
- Test Coverage: ≥95%
- Tüm testler: PASS
- GPU uyumluluğu: Verified
- Memory kullanımı: <1GB

---

## 💡 İPUÇLARI

1. **Her değişiklikten sonra testleri çalıştırın**
   ```bash
   pytest tests/ --maxfail=1
   ```

2. **Commit öncesi tam test**
   ```bash
   pytest && python validate_implementation.py
   ```

3. **Hızlı feedback için watch mode**
   ```bash
   # pytest-watch yüklü ise
   ptw tests/
   ```

4. **Paralel test çalıştırma**
   ```bash
   # pytest-xdist yüklü ise
   pytest -n auto
   ```

---

## 📞 YARDIM

Sorun yaşarsanız:
1. `git status` ile değişiklikleri kontrol edin
2. `pip list | grep upscale` ile UPSCALE kurulumunu doğrulayın
3. Log dosyalarını kontrol edin: `logs/test_*.log`

---

**Başarılar! Testleriniz hazır! 🚀**