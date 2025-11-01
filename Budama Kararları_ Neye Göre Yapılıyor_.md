# Budama Kararları: Neye Göre Yapılıyor?

**Tarih:** 25 Ekim 2025  
**Soru:** Önerilen sistemde budama neye göre yapılacak?

---

## Kısa Cevap

Budama kararları **UPSCALE-Aware Saliency** skoruna göre yapılıyor:

```
Saliency(channel_j) = w_task · S_task(j)           ← Accuracy için
                      - w_benefit · B_struct(j)     ← UPSCALE için
                      + w_degree · C_degree(j)      ← Graph için
                      + w_share · Q_share(j)        ← Pattern için

Düşük saliency → Channel'ı BUDA
Yüksek saliency → Channel'ı KORU
```

---

## Detaylı Açıklama

### 1. İki Aşamalı Süreç

Sistemimizde budama **iki aşamada** gerçekleşiyor:

```
┌─────────────────────────────────────────────────────────────┐
│                    PHASE 1: TRAINING                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Proxy Loss ile γ (channel importance) öğreniliyor         │
│                                                             │
│  Loss = L_task + λ_proxy · (-MRAP̃) + λ_sparse · ||γ||₁    │
│                                                             │
│  Sonuç: Her channel için soft importance score (γ ∈ [0,1]) │
│                                                             │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                   PHASE 2: PRUNING                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Saliency hesaplanıyor (4 bileşen)                         │
│                                                             │
│  En düşük saliency'li channel'lar budanıyor                │
│                                                             │
│  Sonuç: Binary pruning mask (γ ∈ {0,1})                    │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 2. Phase 1: Training ile Soft Importance

**Amaç:** Model'i UPSCALE-friendly yapıya yönlendir

**Nasıl?**

Training sırasında her channel için **learnable importance score** (γ) var:

```python
class ScalableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, ...):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, ...)
        
        # Learnable channel importance
        self.gamma = nn.Parameter(torch.ones(out_channels))
    
    def forward(self, x):
        out = self.conv(x)
        # Channel'ları gamma ile scale et
        out = out * self.gamma.view(1, -1, 1, 1)
        return out
```

**Loss fonksiyonu:**

```python
def training_step(model, inputs, targets):
    # Forward
    outputs = model(inputs)
    
    # 1. Task loss (normal cross-entropy)
    task_loss = F.cross_entropy(outputs, targets)
    
    # 2. Proxy loss (UPSCALE efficiency)
    proxy_loss = 0
    for layer in model.layers_with_gamma:
        gamma = layer.gamma
        connections = consumer_connections[layer.name]
        
        # MRAP̃ hesapla ve minimize et (negatif al)
        proxy_loss += -compute_soft_mrap(gamma, connections, T)
    
    # 3. Sparsity loss (pruning için)
    sparsity_loss = sum(layer.gamma.sum() for layer in model.layers_with_gamma)
    
    # Combined
    total_loss = task_loss + 0.01 * proxy_loss + 0.001 * sparsity_loss
    
    return total_loss
```

**Ne oluyor?**

- **task_loss**: Accuracy'yi koru
- **proxy_loss**: UPSCALE-friendly pattern'lere yönlendir
- **sparsity_loss**: Gamma'ları küçült (pruning için hazırla)

**Sonuç:** Training sonunda her channel için γ ∈ [0,1]

```
γ = [0.95, 0.82, 0.15, 0.91, 0.08, 0.78, ...]
      ↑     ↑     ↑     ↑     ↑     ↑
   önemli önemli  az   önemli  az  önemli
                önemli        önemli
```

**Ama bu henüz budama değil!** Sadece importance öğreniliyor.

### 3. Phase 2: Saliency ile Hard Pruning

**Amaç:** Hangi channel'ları kesinlikle budayacağımıza karar ver

**Nasıl?**

Training bittikten sonra, her channel için **saliency score** hesaplıyoruz. Bu score **4 bileşenden** oluşuyor:

#### Bileşen 1: Task Saliency (S_task)

**Ne ölçüyor?** Channel'ın task accuracy'ye etkisi

**Nasıl hesaplanıyor?**

```python
def compute_task_saliency(model, data_loader):
    """
    Gradient-based saliency.
    """
    model.zero_grad()
    
    # Bir batch üzerinde loss hesapla
    inputs, targets = next(iter(data_loader))
    outputs = model(inputs)
    loss = F.cross_entropy(outputs, targets)
    loss.backward()
    
    # Her channel'ın gradient'ı = task'a etkisi
    saliency = {}
    for name, layer in model.named_modules():
        if hasattr(layer, 'gamma'):
            # |∂L_task/∂γ_j|
            saliency[name] = layer.gamma.grad.abs()
    
    return saliency
```

**Yorum:**
- Yüksek gradient → channel task için önemli → **KORU**
- Düşük gradient → channel task için önemsiz → budabilirsin

**Örnek:**
```
Channel 0: |∂L/∂γ₀| = 0.85  → Çok önemli!
Channel 1: |∂L/∂γ₁| = 0.12  → Az önemli
Channel 2: |∂L/∂γ₂| = 0.03  → Çok az önemli
```

#### Bileşen 2: Structural Benefit (B_struct)

**Ne ölçüyor?** Channel'ı çıkarmanın UPSCALE'e etkisi

**Nasıl hesaplanıyor?**

```python
def compute_structural_benefit(gamma, consumer_connections, proxy):
    """
    Channel'ı çıkarmak MRAP'ı nasıl etkiler?
    """
    benefits = torch.zeros_like(gamma)
    
    for j in range(len(gamma)):
        # Orijinal MRAP cost
        cost_original = compute_soft_mrap(gamma, consumer_connections, T)
        
        # Channel j'yi çıkarırsak
        gamma_modified = gamma.clone()
        gamma_modified[j] = 0
        cost_modified = compute_soft_mrap(gamma_modified, consumer_connections, T)
        
        # Benefit = cost azalması
        benefits[j] = cost_original - cost_modified
    
    return benefits
```

**Yorum:**
- Pozitif benefit → channel'ı çıkarmak MRAP'ı artırır → **BUDA**
- Negatif benefit → channel'ı çıkarmak MRAP'ı azaltır → **KORU**

**Örnek:**
```
Channel 0: B_struct = +0.45  → Çıkarmak iyi (UPSCALE için)
Channel 1: B_struct = -0.12  → Çıkarmak kötü
Channel 2: B_struct = +0.78  → Çıkarmak çok iyi!
```

**Neden bu önemli?**

Diyelim ki Channel 0, tüm consumer'lar tarafından kullanılıyor (star pattern):

```
Consumer A: [1, 0, 0, 1]  ← Channel 0 kullanıyor
Consumer B: [1, 1, 0, 0]  ← Channel 0 kullanıyor
Consumer C: [1, 0, 1, 0]  ← Channel 0 kullanıyor

Channel 0 hepsi tarafından paylaşılıyor → UPSCALE için zor!
```

Eğer Channel 0'ı çıkarırsak:

```
Consumer A: [0, 0, 0, 1]
Consumer B: [0, 1, 0, 0]
Consumer C: [0, 0, 1, 0]

Artık hiç paylaşım yok → Her consumer bağımsız → UPSCALE için kolay!
```

Dolayısıyla B_struct(channel_0) > 0 → **Çıkarmak iyi!**

#### Bileşen 3: Degree Centrality (C_degree)

**Ne ölçüyor?** Channel kaç consumer tarafından kullanılıyor?

**Nasıl hesaplanıyor?**

```python
def compute_degree_centrality(consumer_connections):
    """
    Her channel'ın kaç consumer tarafından kullanıldığını say.
    """
    # consumer_connections: [num_consumers, num_channels]
    degree = consumer_connections.sum(dim=0)  # [num_channels]
    
    # Normalize
    degree_norm = degree / degree.max()
    
    return degree_norm
```

**Yorum:**
- Yüksek degree → çok consumer kullanıyor → kritik → **KORU**
- Düşük degree → az consumer kullanıyor → çıkarılabilir

**Örnek:**
```
Channel 0: 5 consumer kullanıyor → degree = 5 → Merkezi
Channel 1: 1 consumer kullanıyor → degree = 1 → Periferik
Channel 2: 3 consumer kullanıyor → degree = 3 → Orta
```

#### Bileşen 4: Sharing Quality (Q_share)

**Ne ölçüyor?** Channel'ın paylaşım pattern'i ne kadar iyi?

**Nasıl hesaplanıyor?**

```python
def compute_sharing_quality(consumer_connections):
    """
    Channel'ı kullanan consumer'lar birbirleriyle başka channel'ları da
    paylaşıyor mu? (chain pattern = iyi, star pattern = kötü)
    """
    num_channels = consumer_connections.shape[1]
    quality = torch.zeros(num_channels)
    
    for j in range(num_channels):
        # Bu channel'ı kullanan consumer'lar
        users = torch.where(consumer_connections[:, j] > 0)[0]
        
        if len(users) <= 1:
            quality[j] = 1.0  # Paylaşılmıyor = iyi
            continue
        
        # Users birbirleriyle başka channel'ları da paylaşıyor mu?
        chain_score = 0
        for i in range(len(users)):
            for i_prime in range(i+1, len(users)):
                u1, u2 = users[i], users[i_prime]
                # u1 ve u2'nin ortak kullandığı diğer channel'lar
                shared_others = (
                    consumer_connections[u1] * consumer_connections[u2]
                ).sum()
                chain_score += shared_others
        
        # Normalize
        num_pairs = len(users) * (len(users) - 1) / 2
        quality[j] = chain_score / num_pairs
    
    return quality
```

**Yorum:**
- Yüksek quality → chain pattern → iyi paylaşım → **KORU**
- Düşük quality → star pattern → kötü paylaşım → budabilirsin

**Örnek:**

**İyi durum (chain):**
```
Consumer A: [1, 1, 0, 0]  ← Channel 0,1 kullanıyor
Consumer B: [0, 1, 1, 0]  ← Channel 1,2 kullanıyor (A ile 1'i paylaşıyor)
Consumer C: [0, 0, 1, 1]  ← Channel 2,3 kullanıyor (B ile 2'yi paylaşıyor)

Channel 1:
- A ve B paylaşıyor
- A ve B başka channel paylaşmıyor mu? Evet! (1'i paylaşıyorlar)
- Quality yüksek!
```

**Kötü durum (star):**
```
Consumer A: [1, 1, 0, 0]  ← Channel 0,1 kullanıyor
Consumer B: [1, 0, 1, 0]  ← Channel 0,2 kullanıyor (sadece 0'ı paylaşıyor)
Consumer C: [1, 0, 0, 1]  ← Channel 0,3 kullanıyor (sadece 0'ı paylaşıyor)

Channel 0:
- A, B, C hepsi paylaşıyor
- Ama başka ortak channel yok
- Quality düşük!
```

### 4. Combined Saliency

**Tüm bileşenleri birleştir:**

```python
def compute_combined_saliency(
    model, data_loader, gamma, consumer_connections,
    w_task=1.0, w_benefit=0.5, w_degree=0.2, w_share=0.2
):
    """
    UPSCALE-aware saliency hesapla.
    """
    # 1. Task saliency
    S_task = compute_task_saliency(model, data_loader)
    
    # 2. Structural benefit
    B_struct = compute_structural_benefit(gamma, consumer_connections, proxy)
    
    # 3. Degree centrality
    C_degree = compute_degree_centrality(consumer_connections)
    
    # 4. Sharing quality
    Q_share = compute_sharing_quality(consumer_connections)
    
    # Combine
    saliency = (
        w_task * S_task +           # Yüksek = task için önemli
        w_benefit * (-B_struct) +   # Yüksek benefit = düşük saliency
        w_degree * C_degree +       # Yüksek = merkezi
        w_share * Q_share           # Yüksek = iyi pattern
    )
    
    return saliency
```

**Örnek hesaplama:**

```
Channel 0:
  S_task = 0.85      (task için çok önemli)
  B_struct = +0.45   (çıkarmak UPSCALE için iyi)
  C_degree = 0.90    (çok merkezi)
  Q_share = 0.20     (kötü pattern - star)
  
  Saliency = 1.0 * 0.85 - 0.5 * 0.45 + 0.2 * 0.90 + 0.2 * 0.20
           = 0.85 - 0.225 + 0.18 + 0.04
           = 0.845
  
  Yorum: Orta-yüksek saliency (task önemli ama pattern kötü)

Channel 1:
  S_task = 0.12      (task için az önemli)
  B_struct = +0.78   (çıkarmak UPSCALE için çok iyi)
  C_degree = 0.30    (az merkezi)
  Q_share = 0.15     (kötü pattern)
  
  Saliency = 1.0 * 0.12 - 0.5 * 0.78 + 0.2 * 0.30 + 0.2 * 0.15
           = 0.12 - 0.39 + 0.06 + 0.03
           = -0.18
  
  Yorum: Negatif saliency! KESINLIKLE BUDA!

Channel 2:
  S_task = 0.91      (task için çok önemli)
  B_struct = -0.15   (çıkarmak UPSCALE için kötü)
  C_degree = 0.85    (çok merkezi)
  Q_share = 0.95     (mükemmel pattern - chain)
  
  Saliency = 1.0 * 0.91 - 0.5 * (-0.15) + 0.2 * 0.85 + 0.2 * 0.95
           = 0.91 + 0.075 + 0.17 + 0.19
           = 1.345
  
  Yorum: Çok yüksek saliency! KESINLIKLE KORU!
```

### 5. Final Pruning Decision

**Saliency hesaplandıktan sonra:**

```python
def prune_channels(model, saliency, target_sparsity=0.5):
    """
    En düşük saliency'li channel'ları buda.
    """
    for name, layer in model.named_modules():
        if hasattr(layer, 'gamma'):
            # Bu layer'ın saliency'si
            layer_saliency = saliency[name]
            
            # Kaç channel budayacağız?
            num_channels = len(layer.gamma)
            num_to_prune = int(num_channels * target_sparsity)
            
            # En düşük saliency'li channel'ları bul
            _, indices_to_prune = torch.topk(
                layer_saliency, 
                num_to_prune, 
                largest=False  # En küçükler
            )
            
            # Gamma'yı sıfırla
            layer.gamma.data[indices_to_prune] = 0
            
            print(f"{name}: Pruned {num_to_prune}/{num_channels} channels")
            print(f"  Pruned indices: {indices_to_prune.tolist()}")
```

**Örnek:**

```
Layer: conv1 (64 channels, target sparsity: 50%)

Saliency scores:
[0.845, -0.18, 1.345, 0.62, -0.05, 0.91, 0.15, 0.78, ...]
  ↑      ↑      ↑      ↑      ↑     ↑     ↑     ↑
  orta   düşük  yüksek orta   düşük yüksek düşük orta

En düşük 32 channel'ı buda:
- Channel 1 (saliency = -0.18)
- Channel 4 (saliency = -0.05)
- Channel 6 (saliency = 0.15)
- ...

En yüksek 32 channel'ı koru:
- Channel 2 (saliency = 1.345)
- Channel 5 (saliency = 0.91)
- Channel 0 (saliency = 0.845)
- ...
```

---

## Özet: Budama Neye Göre Yapılıyor?

### Kısa Cevap

**Saliency skoruna göre:**

```
Saliency = (Task importance) - (UPSCALE problem) + (Graph quality) + (Pattern quality)
```

- **Düşük saliency** → Channel'ı **BUDA**
- **Yüksek saliency** → Channel'ı **KORU**

### Detaylı Cevap

**4 faktör dikkate alınıyor:**

1. **Task Saliency (S_task)**: Channel task için ne kadar önemli?
   - Yüksek → KORU (accuracy için gerekli)

2. **Structural Benefit (B_struct)**: Channel'ı çıkarmak UPSCALE'e yardımcı mı?
   - Yüksek → BUDA (UPSCALE için problematik)

3. **Degree Centrality (C_degree)**: Channel kaç consumer tarafından kullanılıyor?
   - Yüksek → KORU (merkezi, kritik)

4. **Sharing Quality (Q_share)**: Channel'ın paylaşım pattern'i iyi mi?
   - Yüksek → KORU (chain pattern = iyi)
   - Düşük → BUDA (star pattern = kötü)

### Mevcut Heuristiklerle Karşılaştırma

| Heuristic | Neye bakıyor? | UPSCALE-aware? |
|-----------|---------------|----------------|
| **L1** | Ağırlık magnitude | ❌ Hayır |
| **LAMP** | Layer-adaptive magnitude | ❌ Hayır |
| **FPGM** | Geometric median (redundancy) | ❌ Hayır |
| **HRank** | Feature map rank | ❌ Hayır |
| **Bizim** | Task + UPSCALE + Graph + Pattern | ✅ Evet! |

**Fark:** Sadece bizim yaklaşım UPSCALE export verimliliğini dikkate alıyor!

---

## Pratik Örnek

**Senaryo:** ResNet-50, conv1 layer (64 channel), %50 sparsity

**Mevcut Heuristic (LAMP):**
```
Channel importance = magnitude
Channel 0: magnitude = 0.85 → KORU
Channel 1: magnitude = 0.12 → BUDA
...

Sonuç: 32 channel budandı
UPSCALE export: MRAP = 1250 (suboptimal)
```

**Bizim Yaklaşım (UPSCALE-Aware Saliency):**
```
Channel 0: 
  - magnitude = 0.85 (yüksek)
  - ama star pattern (kötü)
  - structural benefit = +0.45 (çıkarmak iyi)
  → Saliency = 0.60 (orta) → BUDA

Channel 1:
  - magnitude = 0.12 (düşük)
  - chain pattern (iyi)
  - structural benefit = -0.10 (çıkarmak kötü)
  → Saliency = 0.45 (orta-düşük) → BUDA

Channel 2:
  - magnitude = 0.91 (çok yüksek)
  - chain pattern (iyi)
  - structural benefit = -0.15 (çıkarmak kötü)
  → Saliency = 1.35 (çok yüksek) → KORU

Sonuç: 32 channel budandı (ama UPSCALE-friendly seçim)
UPSCALE export: MRAP = 1650 (optimal!)
```

**Fark:** Aynı sparsity, ama daha iyi UPSCALE efficiency!


