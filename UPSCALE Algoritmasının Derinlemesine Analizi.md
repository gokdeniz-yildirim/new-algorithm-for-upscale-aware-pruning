# UPSCALE Algoritmasının Derinlemesine Analizi 

**Yazar**: Manus AI
**Tarih**: 23 Eylül 2025

## Özet

Bu rapor, Apple tarafından geliştirilen ve kısıtsız kanal budaması (unconstrained channel pruning) için bir dışa aktarım (export) mekanizması sunan UPSCALE [1] algoritmasının derinlemesine bir analizini sunmaktadır. Rapor, algoritmanın temelini oluşturan makalenin, açık kaynak kodlu GitHub deposunun ve ilgili akademik literatürün kapsamlı bir incelemesine dayanmaktadır. Analiz, UPSCALE'in matematiksel temelini, özellikle çizge tabanlı (graph-based) kanal yeniden sıralama (channel reordering) yaklaşımını detaylandırmaktadır. 

--- 

## 1. Giriş

Derin sinir ağlarının (Deep Neural Networks - DNNs) modern yapay zeka uygulamalarındaki başarısı, artan model boyutları ve hesaplama maliyetleri ile birlikte gelmektedir. Bu durum, özellikle kaynak kısıtlı ortamlarda (örneğin mobil cihazlar) modellerin verimli bir şekilde çalıştırılmasını zorlaştırmaktadır. Model sıkıştırma (model compression) teknikleri, bu zorluğun üstesinden gelmek için kritik bir rol oynamaktadır.

### 1.1. Model Sıkıştırma ve Kanal Budama (Channel Pruning)

Kanal budama, sinir ağlarındaki evrişimli (convolutional) katmanlardan tüm kanalları (filtreleri) kaldırarak model boyutunu ve çıkarım zamanı gecikmesini (inference latency) azaltan, oldukça etkili bir yapısal budama (structured pruning) yöntemidir. Bireysel ağırlıkları kaldıran yapısal olmayan (unstructured) budamanın aksine, kanal budama standart donanım ve BLAS gibi optimize edilmiş kütüphanelerle doğrudan uyumlu, daha ince ve verimli modeller üretir.

### 1.2. Kısıtlı (Constrained) ve Kısıtsız (Unconstrained) Budama Problemi

Kanal budama, özellikle ResNet gibi artık bağlantılara (residual connections) veya Inception gibi çok dallı (multi-branch) yapılara sahip modern mimarilerde önemli bir zorluk ortaya çıkarır. Bir tensörün birden fazla katman tarafından kullanıldığı durumlarda, her bir dal farklı kanalları budamak isteyebilir. 

> **Kısıtlı Budama (Constrained Pruning)**: Geleneksel yaklaşım, aynı tensörü kullanan tüm dalları aynı kanalları budamaya zorlamaktır. Bu, modelin kolayca dışa aktarılmasını sağlar ancak budama desenlerinin esnekliğini kısıtlayarak modelin doğruluğuna (accuracy) önemli ölçüde zarar verir [2].

> **Kısıtsız Budama (Unconstrained Pruning)**: Her dalın bağımsız olarak istediği kanalı budamasına izin verir. Bu, doğruluk potansiyelini en üst düzeye çıkarır ancak ciddi bir soruna yol açar: **bellek kopyalama (memory copy)**. Farklı dallar farklı kanallara ihtiyaç duyduğunda, çıkarım sırasında bu kanalları bir araya getirmek için bellek içinde bitişik (contiguous) olmayan verilerin kopyalanması gerekir. Bu kopyalama işlemleri o kadar maliyetlidir ki, budanmış modelin budanmamış modelden daha yavaş çalışmasına neden olabilir.

### 1.3. UPSCALE Algoritmasının Sunduğu Çözüm

UPSCALE, bu ikileme (doğruluk ve gecikme arasında seçim yapma zorunluluğu) zarif bir çözüm sunar. Algoritmanın temel fikri, budama sonrası kanalları akıllıca **yeniden sıralayarak** (reordering) bellek kopyalama ihtiyacını en aza indirmektir. Böylece, kısıtsız budamanın getirdiği doğruluk avantajından, gecikme maliyetine katlanmadan faydalanmayı mümkün kılar.

## 2. UPSCALE Algoritmasının Detaylı Analizi

### 2.1. Temel Yaklaşım: Kanal Yeniden Sıralama

UPSCALE, hangi kanalların budanacağına karar vermez. Bu kararı, LAMP [3], FPGM [4] veya HRank [5] gibi mevcut budama heuristiklerine bırakır. UPSCALE'in görevi, bu budama kararları verildikten sonra, kalan kanalları en verimli şekilde nasıl düzenleyeceğini bulmaktır. Amaç, bir sonraki katmanın ihtiyaç duyduğu kanalların bellekte bitişik (contiguous) bloklar halinde yer almasını sağlamaktır.

### 2.2. Matematiksel Formülasyon: Çizge Tabanlı Optimizasyon

Algoritmanın kalbi, bu yeniden sıralama problemini bir çizge (graph) optimizasyon problemine dönüştürmesidir.

- **Problem Formülasyonu**: Ağ, bağımsız olarak ele alınabilecek "üretici-tüketici" (producer-consumer) segmentlerine ayrılır. Bir segment içindeki tüketici katmanlar, bir çizgenin düğümleri olarak modellenir.
  - **Düğümler (Nodes)**: Her düğüm, bir tüketici katmanın ihtiyaç duyduğu kanal grubunu temsil eder.
  - **Kenarlar (Edges)**: İki düğüm (tüketici) arasında bir kenar, bu iki tüketicinin ortak kanalları paylaştığı anlamına gelir.

- **Maliyet Fonksiyonu**:
  - **Düğüm Maliyeti**: Pozitif bir değerdir ve o düğümdeki (tüketicinin istediği) kanal sayısına eşittir.
  - **Kenar Maliyeti**: Negatif bir değerdir ve iki komşu düğümün paylaştığı kanal sayısına eşittir.

- **Amaç (Objective)**: Bu çizge üzerinde **döngüsüz en yüksek maliyetli yolu (maximum cost acyclic path - MRAP)** bulmaktır. Bir yolun toplam maliyeti, sezgisel olarak, o yol boyunca sıralanacak **benzersiz (unique)** kanal sayısını maksimize etmeye karşılık gelir. Bu, en fazla sayıda kanalın bitişik hale getirilmesini ve dolayısıyla en az sayıda bellek kopyalaması yapılmasını sağlar.

### 2.3. Algoritmanın Adım Adım İşleyişi

GitHub deposundaki `src/upscale/pruning/reorder.py` dosyasının analizine göre algoritma şu adımları izler:

1.  **Segmentasyon**: Ağ, bağımsız olarak budanabilecek segmentlere ayrılır.
2.  **Çizge Oluşturma**: Her segment için tüketicilerden bir çizge oluşturulur.
3.  **MRAP Bulma**: Çizge üzerinde en yüksek maliyetli yol bulunur.
4.  **Sıralama**: Bulunan yola göre kanallar yeniden sıralanır. Yol üzerindeki kanallar bitişik hale getirilir.
5.  **Ağırlıkların Güncellenmesi**: Üretici ve tüketici katmanların ağırlık matrisleri, bu yeni kanal sıralamasına göre permütasyon matrisleri ile güncellenir.

## 3. İlgili Literatür Taraması

UPSCALE, model sıkıştırma ve optimizasyon alanındaki birkaç önemli araştırma konusuyla kesişmektedir.

- **Yapısal Budama (Structured Pruning)**: Literatürde, filtreleri önemlerine göre sıralayan (filter ranking), düzenlileştirme (regularization) veya sinir ağı mimari araması (neural architecture search) gibi çeşitli yapısal budama yöntemleri bulunmaktadır [6]. UPSCALE, bu yöntemlerin herhangi biriyle birlikte çalışabilen, onlardan bağımsız bir dışa aktarım aracıdır.

- **Önem Skorlama Heuristikleri**: UPSCALE'in kullandığı LAMP [3], FPGM [4] ve HRank [5] gibi heuristikler, hangi kanalların "daha az önemli" olduğunu belirlemek için farklı matematiksel prensipler kullanır. Örneğin, LAMP katman uyarlamalı bir büyüklük (magnitude) skoru kullanırken, FPGM geometrik medyanı kullanarak yedekli (redundant) filtreleri bulur ve HRank ise özellik haritalarının (feature maps) rank'ını analiz eder.

- **Bellek Optimizasyonu**: Derin öğrenme modellerinde bellek verimliliği aktif bir araştırma alanıdır. Tensörlerin bellekte bitişik (contiguous) olmamasının yarattığı performans sorunları ve `contiguous()` gibi operasyonların maliyeti bilinmektedir. UPSCALE, bu soruna donanım seviyesinde bir çözüm aramak yerine, ağın yapısını değiştirerek yazılım seviyesinde bir çözüm sunmasıyla ayrışır.


