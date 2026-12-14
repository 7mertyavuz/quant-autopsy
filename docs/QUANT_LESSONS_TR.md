# Saha Notları: 1 Dolar Riske Atmadan Önceki 22 Sessiz Tuzak

> Olasılık tahmin motorları, çok-ajanlı Karmaşık Uyarlanabilir Sistem (CAS) piyasa simülasyonları ve çoklu-varlık icra denetimlerinden çıkarılmış gerçek başarısızlık anatomileri.

---

## Kategori A — İstatistik ve Kalibrasyon Tuzakları

### 1. Çizmek ≠ Sermaye Onaylamak
Bir tahmin motoru görselleştirme için her zaman olasılık yelpazesi çizebilir. **Yelpaze çizmek sermaye tahsisi hakkı vermez.** Örneklem-dışı dilimlerde ampirik kapsama bandı (ör. %50 bandın gerçekte ~%50 outcome yakalaması) ve proper skorlama (**CRPS**) geçmedikçe sermaye çarpanı **0.0** kalmalıdır.

### 2. Negatif Kontrol Eksikliği (Saf Gürültüyü Ödüllendirmek)
Topluluk yollarını yeniden ağırlıklandırırken veya gating parametresi $\lambda$ ayarlarken dağılımın daralması (Kish ESS düşüşü) bilgi içermeyen rastgele veride bile şans eseri ortalama CRPS veya Sharpe iyileşmesi üretebilir.
- **Çözüm:** Çıplak ortalama kıyaslaması yasaktır. Eşli Diebold-Mariano / HAC testi + saf gürültü üzerinde negatif kontrol testi (`negative_control_gate`) zorunludur.

### 3. Bileşik Modellerde Varyans Çift-Sayımı (Bates Tuzağı)
Sıçramalı serilerde uzun vadeli difüzif varyans $\theta = \mathrm{ort}(r^2)$ olarak alınırsa, $\theta$ **zaten sıçrama varyansını içerir**. Üzerine ayrı sıçrama terimi eklemek aynı varyansı iki kez enjekte eder ve dağılımın ortasını boşaltır.
- **Çözüm:** Yerel bipower ölçek taramasıyla sıçramaları ayıklayıp yerel medyanla değiştirdikten sonra difüzif varyansı tahmin et (`bates_jump_stripped_variance`).

### 4. Kalibresiz Kelly / `conf²` Kaldıraç Yanılsaması
Kelly formülü $f^* = \frac{p(b+1)-1}{b}$ yalnızca $p$ **gerçek kalibre olasılık** olduğunda optimaldir. Aşırı güvenli tahminlere Kelly veya `conf²` uygulamak kenar yaratmaz — tahmin hatasını kaldıraçla çarpıp geometrik büyümeyi batırır (`uncalibrated_kelly_fraction`).

---

## Kategori B — Gelecek Sızıntısı, Veri ve Hayatta Kalma Tuzakları

### 5. Tüm Örneklem Normalizasyonu ve Kaydırılmamış Medyanlar
Özellik ölçeklemede (`median`, `mean`, `std`) gelecek barları da gören sabit/merkezi istatistik kullanmak, geç dönem rejim şoklarını geçmişe sızdırır (`causal_expanding_median` yalnızca `[:t]` dilimini görür).

### 6. Delist Buharlaşması (Hayatta Kalma Yanılsaması)
Borsadan düşen varlığı terminal barda sessizce `0.0` ile maskelemek, özellikle dip-avcılığı / ortalamaya dönüş stratejilerinde `-80% / -92%` gibi gerçek çöküş kayıplarını saklar (`survivorship_mtm_step` terminal kaybı bilanço adımına yazar).

### 7. Eksik Skorları `NaN -> 0.0` İle Zehirlemek
Aktif olmayan varlıkları kesitsel z-skordan *önce* sıfırlamak, ortalamayı sıfıra çeker ve standart sapmayı bozar. Kesitsel normalizasyon boyunca maskeli girişler `NaN` korunmalıdır (`cross_sectional_zscore`).

---

## Kategori C — Mühendislik ve Sözleşme Sessizlikleri

### 8. Uygulanamaz Optimizatörün Sessizce `1/N` Döndürmesi
Kapasite uçurumu nedeniyle amaç fonksiyonu $-\infty$ döndürdüğünde, başlangıç noktası `w0 = 1/N` uygulanamazsa `-inf > -inf` koşulu `False` olur. Döngü hiçbir adım atmadan kırılır ve `"yakınsadı"` sanılan **`1/N` eşit ağırlık** sessizce geri döner!
- **Çözüm:** Başlangıç brüt ölçeğini ikili aramayla uygulanabilir bölgeye çek veya açık başarısızlık bayrağı dön (`projected_ascent_with_feasibility`).

### 9. Kendinden Türetilen Eksik Şema Alanı (`getattr(..., 0.0)`)
Sözleşmede `mid` alanı eksik kaldığında `mid = microprice / (1 + getattr(..., 0.0)); dev = microprice/mid - 1` çökmeden her zaman tam `0.0` üretir ve mikroyapı faktörünü aylarca sessiz ölü yola çevirir.

### 10. "Testler Geçiyor" Altında Sessiz Model Kayması
Yeni bir deneysel katman eklendikten sonra birim testlerinin geçmesi, doğrulanmış davranışın korunduğu anlamına gelmez. Altın çıktı kilidi (`check_temporal_truncation`) ve opt-in bayrak şarttır.

---

## Kategori D — İcra, Ciro ve Tahsis Tuzakları

### 11. Mikroyapı IC'si vs Gerçekleşen Net Kâr + İyimser Maker Çıkışı
Tick düzeyinde pozitif IC'ye sahip bir sinyal; VIP0 Taker komisyonu, yarım-spread ve gecikme altında net ekside erir (`ExecutionCourt`). Ayrıca stop-loss ve horizon kapanışlarını ücretsiz Maker varsaymak tail maliyetini gizler (`symmetric_exit_shield=True`). Benzer şekilde yüksek IC'li hızlı sinyaller ~4–10 bps sürtünmenin üzerinde düşük cirolu yavaş trend sinyallerine yenilir.

### 12. Düz Kitapta Ters-Vol ve Çift Volatilite Normalizasyonu Paradoksu
Ters-volatilite "varyans = risk" varsayar. Çoğu gün düz duran bir kitapta düşük varyans riski değil **hareketsizliği** ölçer; tabansız `1/vol`, sermayenin %50+'sını düz kitaba yığıp günlük gürültüyle ciro ücreti yakar (`04_double_vol_norm_paradox.py`). Zaten vol-ölçeklenmiş bacakları ikinci kez ters-vol/ERC ile ezmek de çeşitlendirmeyi bozar.

---

## Kategori E — Çoklu Zaman Ufku, Korelasyon ve Çıkış Tuzakları

### 13. Geçici Lead-Lag Gürültüsünün Sıralayıcıları Zehirlemesi
Örneklem-içi küçük (`|r| ~ 0.01–0.04`) ve örneklem-dışı kalıcılığı sıfıra yakın çapraz-varlık öncül/ardıl (lead-lag) ilişkileri kesitsel bir sıralayıcıya eklendiğinde gerçek yapısal sinyalleri seyreltir, pozisyon değişim maliyetini şişirir ve örneklem-dışı Sharpe'ı eksiye çevirir (`07_ephemeral_correlation_noise.py`).

### 14. "Korelasyon Pusulası" Eleme ve Zorla Hedge Yanılgısı
Korelasyonlu sektör liderlerini elemek (`rho >= 0.50`) veya Short bacağını özellikle Long sepetle yüksek korelasyonlu varlıklara kaydırmak kâğıt üstünde çeşitlendirme gibi görünse de gerçek sektör rotasyonlarında liderlerin zaten birlikte hareket etmesi gerekir; bu müdahale liderler yerine zayıf takipçileri seçtirir (`07_ephemeral_correlation_noise.py`). **Kural:** Korelasyonu yön seçici pusula değil, sistemik risk freni olarak kullanın.

### 15. Tek Potada "Çorba Model" ve Akış–Geri Çekilme İptali
Kısa ömürlü ani emir akışı ile daha yavaş yapısal geri çekilme (pullback) sinyallerini tek bir doğrusal skorda toplamak **yıkıcı girişime** yol açar (`08_destructive_horizon_soup.py`). Yükselen trenddeki sağlıklı bir geri çekilme anında anlık akış doğası gereği negatiftir; iki sinyali toplamak geçerli girişleri iptal eder ve komisyon yakar. Çözüm, uyumsuz zaman ölçeklerini birbirine karışmayan ortogonal ceplerde tutmaktır.

### 16. Erken Başabaş Boğması ve Zirve Yakınında Konveks Piramit Tuzağı
Kârı korumak için stop seviyesini erken `+0.5%` başabaşa çekmek veya kâr-al tavanını daraltmak, sağ-kuyruk kazananların normal volatil nefes almalarında erken stop olmaya yol açar ve portföy MaxDD'sini düşürmez (`09_early_breakeven_and_pyramid_trap.py`). Tersine, uzamış fiyatlara `+5.5%` sonrası agresif `2x` piramit eklemek zirve riskini ortalamaya dönüş alanının tam önüne yığarak MaxDD'yi katlar.

### 17. Şelale Düşüşlerini Shortlama ve Kalibresiz Sigmoid Ölü Bölgesi
Sert çoklu-bar çöküş şelalelerini körlemesine shortlamak şiddetli V-dönüş squeeze tuzaklarına yakalanır (`~%31` kazanma oranı, net eksi getiri — `10_waterfall_short_and_sigmoid_deadzone.py`). Ayrıca küçük ölçekli çevrimiçi ağırlık çarpımlarını `w^T f` z-skoru olmadan sabit sigmoide sokmak kapıyı `[0.37, 0.52]` "ölü bölgesine" kilitlerken, sağa çarpık getirilerden ham `mean(r)` çıkarmak güncellemelerin çoğunu negatife çevirip kaldıraç çarpanını sistematik olarak `1.0x` altına bastırır. Nedensel kayan z-skoru ve sıfır-merkezli sınırlı ödül dönüşümü kullanın.

---

## Kategori F — Çoklu Deneme, Rejim Karmaşıklığı ve Canlı İcra Tuzakları

### 18. Dar Havuzlu DSR Yanılsaması ve Yeni OOS Kanıtsız Karmaşıklık Şişmesi
Deflated Sharpe Ratio (DSR) hesabında standart sapma ($\sigma_{\text{SR}}$) yalnızca tek bir betikteki yakın Sharpe'lı aday kümesinden alınırsa dağılım yapay olarak daralır ve DSR sahte biçimde `1.00` çıkar. Tüm araştırma geçmişindeki kümülatif deneme havuzu birleştirildiğinde gerçek istatistiksel güç (ör. `0.95` eşiğinin altında) ortaya çıkar. Benzer şekilde, tarihsel backtest Sharpe'ını artıran karmaşık veya yüksek kaldıraçlı modülleri yeni örneklem-dışı (OOS) veride sıfır katkı üretmelerine rağmen canlıya almak saf seçim yanlılığıdır; doğrulanmamış modüller gerçek emir yetkisi olmadan **gölge modda (shadow mode)** izlenmelidir.

### 19. Bit-Özdeş Replay Paritesi ≠ Piyasa Gerçekliği ve Testnet Markout Yanılsaması
`$0.000000` backtest/canlı replay paritesi, yüzlerce geçen birim testi ve kesintisiz WebSocket çalışması yalnızca **yazılım determinizmini** kanıtlar; gerçek piyasada net pozitif getiri garanti etmez. Aynı şekilde yapay ve sığ Testnet/Demo emir defterlerinde ölçülen pozitif pasif (GTX) markout rakamları Mainnet'teki ters seçimi (*adverse selection*) temsil etmez; gerçek icra kalitesi ve markout yalnızca Mainnet'te yeterli dolum örneklemiyle ölçülebilir.

### 20. Kutu Kısıtsız Beta-Nötr Ağırlıklandırmada Düşük-Beta Yoğunlaşması
Long ve Short bacaklarının piyasa betasını eşitlemek için $1/\beta_i$ ölçeklemesi üst/alt kutu kısıtı olmadan uygulandığında, piyasa betası çok düşük olan varlıklar (ör. stabilize/altın tokenları) bir bacağın sermayesinin `%50+` kısmını tek başına yutar. Çeşitlendirilmiş kesitsel sepet fark edilmeden tek varlıklı yoğunlaşmış bir bahse dönüşür.

### 21. Asimetrik `MIN_NOTIONAL` Kayması ve Eşli L/S Sepetlerde Kör `ISOLATED` Marjin
Ayı rejiminde Long bacağını yarıya indiren asimetrik ölçekleme küçük sermayeyle birleştiğinde, borsa `MIN_NOTIONAL` sınırının altında kalan emirleri sessizce atlamak yalnızca yüksek alt-limitli Long bacakları düşürür ve portföyü istemsizce aşırı Short yönlü hâle getirir. Diğer yandan piyasa-nötr Long/Short sepetlerde körlemesine `ISOLATED` marjine geçmek, sert piyasa sıçramalarında kârdaki bacağın zarardaki bacağı korumasını engeller ve portföy net yatayken tek bacak erken tasfiye olur. Çözüm: ayrı izole alt-hesapta `CROSSED` marjin + merkezi brüt/net maruziyet tavanı + ADL quantile izlemesidir.

### 22. Teyitsiz İptal Çift Dolumu, Terk Edilen Bacaklar ve Kısıtlı Tasfiye Akışları
Eşli Long/Short icrasında dolmayan pasif Maker bacağını iptal edip terk etmek piyasa-nötr portföyü bir anda yönlü bahse çevirir; buna karşılık `GTX` iptali borsadan kesinleşmeden `IOC` tamamlama emri göndermek çift dolum riski doğurur. Sığ varlıklar emir öncesi L2 spread/derinlik kapısıyla aday havuzundan elenmeli; giriş akışı `GTX → kesin iptal teyidi → tavan fiyatlı IOC → tamamlanmazsa karşı bacağı küçültme` şeklinde kurulmalıdır. Ek olarak kamuya açık borsa tasfiye WebSocket akışları hız sınırlıdır (ör. sembol başı saniyede en büyük 1 olay) ve toplam tasfiye hacmini vermez; bu akış tekil alfa değil, öncelikle pasif girişleri durduran kaskad soğuma kalkanı olarak kullanılmalıdır.
