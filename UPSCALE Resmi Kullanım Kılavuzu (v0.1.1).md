# UPSCALE Resmi Kullanım Kılavuzu (v0.1.1)
## Kaynak Dokümantasyona Dayalı Rehber

**Kaynak**: UPSCALE: Unconstrained Channel Pruning (ICML 2023)  
**Paper Link**: https://openreview.net/forum?id=25fe54GXLo  
**GitHub**: https://github.com/apple/ml-upscale  
**Güncel Versiyon**: 0.1.1 (14 Temmuz 2023)  
**Yazarlar**: [Alvin Wan](https://alvinwan.com), [Hanxiang Hao](https://scholar.google.com/citations?user=IMn1m2sAAAAJ&hl=en&oi=ao), [Kaushik Patnaik](https://openreview.net/profile?id=~Kaushik_Patnaik1), [Yueyang Xu](https://github.com/inSam), [Omer Hadad](https://scholar.google.com/citations?user=cHZBEjQAAAAJ&hl=en), [David Güera](https://davidguera.com), [Zhile Ren](https://jrenzhile.com), [Qi Shan](https://scholar.google.com/citations?user=0FbnKXwAAAAJ&hl=en)

---

## 1. UPSCALE Nedir?

UPSCALE (Unconstrained Channel Pruning Export), kanal budama (channel pruning) için bir export utility'sidir. Makalede belirtildiği üzere, geleneksel kanal budama yöntemleri iki seçenekle karşı karşıyadır:

1. **Kısıtlı Budama (Constrained Pruning)**: Tüm dallar aynı kanalları budar
   - Avantaj: Export kolay, memory copy yok
   - Dezavantaj: Doğruluk düşük

2. **Kısıtsız Budama (Unconstrained Pruning)**: Her dal farklı kanalları budayabilir
   - Avantaj: Doğruluk yüksek
   - Dezavantaj: Memory copy'ler nedeniyle yavaş çıkarım

UPSCALE, kanal yeniden sıralama (channel reordering) ile bu problemi çözer. Makalede belirtildiği gibi, "reordering channels can keep subsets of the tensor contiguous" ve "contiguous slices of a tensor are 'free' to use, without memory copies."

## 2. Kurulum

README.md'ye göre:

```bash
pip install apple-upscale
```

Alternatif olarak kaynak koddan:

```bash
git clone git@github.com:apple/ml-upscale.git
cd upscale
pip install -e .
```

Test çalıştırma:
```bash
py.test src tests --doctest-modules
```

## 3. Temel Kullanım

README.md'deki Quick Start örneği:

```python
import torch, torchvision
from upscale import MaskingManager, PruningManager

x = torch.rand((1, 3, 224, 224), device='cuda')
model = torchvision.models.get_model('resnet18', pretrained=True).cuda()  # get any pytorch model
MaskingManager(model).importance().mask()
PruningManager(model).compute([x]).prune()
```

## 4. Desteklenen Pruning Heuristikleri

README.md'ye göre, UPSCALE aşağıdaki heuristikleri destekler:

- **Magnitude** ([L1](https://arxiv.org/abs/1608.08710) ve [L2](https://arxiv.org/abs/1608.03665))
- **[LAMP](https://arxiv.org/abs/2010.07611)**
- **[FPGM](https://arxiv.org/abs/1811.00250)** 
- **[HRank](https://arxiv.org/abs/2002.10179)**

### 4.1. Heuristic Kullanımı

README.md'deki örnekten:

```python
from upscale.importance import LAMP
MaskingManager(model).importance(LAMP()).mask(amount=0.25)
```

**Not**: README.md'de `UpscaleManager.mask` yerine `MaskingManager(...).importance(...).mask` kullanımı gösterilmiştir.

`amount=0.25` parametresi %25 kanal budama anlamına gelir.

### 4.2. HRank Kullanımı

README.md'deki açıklamaya göre, HRank için özel işlem gerekir:

```python
from upscale.importance import HRank

# HRank için birkaç forward pass gerekli
heuristic = HRank()
heuristic.register(model)
for _ in range(10):
    model(torch.rand((1, 3, 224, 224), device='cuda'))
heuristic.deregister(model)

MaskingManager(model).importance(heuristic).mask()
PruningManager(model).compute([x]).prune()
```

## 5. Manuel Kanal Budama

README.md'ye göre:

```python
model.conv0.weight[:, 24] = 0
```

Sonra export:

```python
PruningManager(model).compute([x]).prune()
```

## 6. İleri Düzey Kullanım

### 6.1. Segment Erişimi

README.md'deki Advanced bölümünden:

```python
for segment in MaskingManager(model).segments():
    # prune each segment in the network independently
    for layer in segment.layers:
        # layers in the segment
```

### 6.2. Baseline Export

Makale sonuçlarını reproduce etmek için:

```python
PruningManager(model).compute([x]).prune(baseline=True)
```

## 7. Paper Sonuçlarını Reproduce Etme

README.md'deki Paper bölümünden:

```bash
python paper/main.py resnet18
```

Komut satırı parametreleri:

```
usage: main.py [-h] [--side {input,output} [{input,output} ...]]
               [--method {constrained,unconstrained} [{constrained,unconstrained} ...]]
               [--amount AMOUNT [AMOUNT ...]] [--epochs EPOCHS] 
               [--heuristic {l1,l2,lamp,fpgm,hrank}] [--global] [--out OUT] 
               [--force] [--latency] [--clean]
               model

positional arguments:
  model                 model to prune

options:
  -h, --help            show this help message and exit
  --side {input,output} [{input,output} ...]
                        prune which "side" -- producers, or consumers
  --method {constrained,unconstrained} [{constrained,unconstrained} ...]
                        how to handle multiple branches
  --amount AMOUNT [AMOUNT ...]
                        amounts to prune by. .6 means 60 percent pruned
  --epochs EPOCHS       number of epochs to train for
  --heuristic {l1,l2,lamp,fpgm,hrank}
                        pruning heuristic
  --global              apply heuristic globally
  --out OUT             directory to write results.csv to
  --force               force latency rerun
  --latency             measure latency locally
  --clean               clean the dataframe
```

## 8. Makale Sonuçları

Makalede belirtilen ana sonuçlar:

### 8.1. Doğruluk İyileştirmeleri

Unconstrained pruning, constrained pruning'e göre ImageNet'te ortalama 2.1 puan iyileştirme sağlar:

- DenseNet (+16.9)
- EfficientNetV2 (+7.9)  
- ResNet (+6.2)

### 8.2. Latency İyileştirmeleri

UPSCALE export, baseline export'a göre 2×'e kadar hızlanma sağlar.

## 9. Versiyon 0.1.1 Güncellemeleri

GitHub Release sayfasına göre, v0.1.1'de şu düzeltmeler yapılmıştır:

- **external API fixes for example in README**: README'deki örneklerde API kullanımı düzeltilmiştir
- **HRank heuristic fixes**: HRank heuristiği ile ilgili düzeltmeler yapılmıştır

## 10. Kod Organizasyonu

GitHub'daki kaynak kod yapısı:

```
src/upscale/
├── masking/          # Masking işlemleri
├── pruning/          # Pruning ve export algoritması
└── __init__.py       # Ana interface
```

README.md'de belirtildiği gibi, `src/upscale/pruning/README.md` dosyasında core export algoritmasının organizasyonu hakkında detaylar bulunur.

## 11. Development

README.md'deki Development bölümünden:

```bash
git clone git@github.com:apple/ml-upscale.git
cd upscale
pip install -e .
```

Test çalıştırma:
```
py.test src tests --doctest-modules
```

## 12. Citation

README.md'de belirtilen citation:

```bibtex
@inproceedings{wan2023upscale,
  title={UPSCALE: Unconstrained Channel Pruning},
  author={Alvin Wan and Hanxiang Hao and Kaushik Patnaik and Yueyang Xu and Omer Hadad and David Guera and Zhile Ren and Qi Shan},
  booktitle={ICML},
  year={2023}
}
```

---

**Düzeltmeler (v0.1.1'e göre):**
- Paper linki OpenReview'e güncellendi
- Yazar linklerinin güncel halleri eklendi
- API kullanımında `UpscaleManager` yerine `MaskingManager` kullanımı düzeltildi
- HRank heuristic kullanımı için özel talimatlar eklendi
- v0.1.1 release notes'ları dahil edildi

*Bu kılavuz tamamen UPSCALE v0.1.1 README.md dosyasından ve GitHub release sayfasından alınan resmi bilgilere dayanmaktadır.*
