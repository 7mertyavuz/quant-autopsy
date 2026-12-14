<div align="center">

# 🩻 quant-autopsy

**Kantitatif finans için adli tanı araç kiti ve backtestlerde çalışan stratejilerin canlıda neden öldüğünü gösteren yeniden üretilebilir otopsi arşivi.**

🌐 [English](README.md) · **Türkçe**

<br/>

![tests](https://img.shields.io/badge/testler-26%20gecti-2ea44f?style=flat-square)
![python](https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)
![license](https://img.shields.io/badge/lisans-MIT-black?style=flat-square)
![data](https://img.shields.io/badge/veri-%25100%20sentetik%20%2F%20yeniden%20uretilebilir-8b5cf6?style=flat-square)

</div>

---

> **Açık kaynaklı kantitatif repoların çoğu seçmece 4.0 Sharpe eğrileri gösterir.**  
> **Bu repo, 1 dolar riske atmadan önce kendi stratejilerinizi çürütmeniz için cerrahi araçlar ve yeniden üretilebilir otopsiler sunar.**

`quant-autopsy` içindeki tüm modüller ve vaka analizleri **%100 sentetik, çevrimdışı, deterministik** olup olasılık kalibrasyon kapıları, Karmaşık Uyarlanabilir Sistem (CAS) piyasa simülasyonları ve çoklu-varlık icra denetimlerinden çıkarılmıştır.

---

## 🔍 Adli Doğrulama Hattı

```mermaid
flowchart LR
    S["📈 Sinyal / Strateji"] --> L["1. Sızıntı & İleri Bakış Denetimi<br/>causal_expanding_median<br/>check_temporal_truncation"]
    L --> C["2. Kalibrasyon & Stilize Gerçekler<br/>stylized_facts_audit · CRPS<br/>negative_control_gate · DSR"]
    C --> E["3. İcra Mahkemesi<br/>VIP0 Taker/Maker · Gecikme<br/>symmetric_exit_shield"]
    E --> A["4. Güvenli Tahsis & Şok Kalkanı<br/>spinu_erc_weights · QLIKE Cov<br/>RoughShockDetector (Lévy + Stiefel)"]
    A -->|Tüm Kapılar Geçerse| OK["✅ Sermaye Konuşlandır"]
    C -->|Kalibresiz / Gürültü| ZERO["🛑 Sermaye = 0.0"]
    E -->|Net Kenar Negatif| KILL["💀 Canlıda Ölü"]
```

---

## 🧪 Yeniden Üretilebilir Otopsi Paketi (Doğrulanmış Çıktılar)

Tüm paketi 3 saniyenin altında çalıştırın: `PYTHONPATH=src:examples python examples/run_all.py`

| # | Otopsi Betiği | İncelenen Patoloji | Ölçülen Temel Bulgu (Sentetik Deterministik Koşum) |
|---|---|---|---|
| **01** | [`01_hft_taker_trap.py`](examples/01_hft_taker_trap.py) | Tick düzeyinde alfa vs VIP0 Taker + spread + gecikme | Pozitif brüt IC (`+0.0449`) sıfır maliyetli kâğıtta **`+610.9 bps`** kazanırken; asimetrik Maker'da **`-334.9 bps`**, simetrik Maker'da **`-749.9 bps`**, VIP0 Taker'da **`-2098.0 bps`** (`%7.5` kazanma) erir |
| **02** | [`02_lookahead_and_delist_audit.py`](examples/02_lookahead_and_delist_audit.py) | Gelecek sızıntısı, delist silme, Bates çift sayımı, boş gürültü | Delist olan `-%92` barı silmek nihai varlığı şişirir (`0.5535` vs dürüst `0.3341`); naif Bates varyansı sıçrama-temizlenmiş varyansın **20.9× katıdır** (`0.002838` vs `0.000136`); çıplak seçici beyaz gürültüde **%47.5 yanlış pozitif** verir |
| **03** | [`03_high_ic_turnover_breakeven.py`](examples/03_high_ic_turnover_breakeven.py) | Yüksek-IC hızlı sinyal vs yavaş trend (komisyon başa-başı) | Hızlı sinyal (`IC +0.0839`, ciro `1.63`) `0 bps`'de öndedir (`+9.51` vs `+8.75`), **`8 bps`** sürtünmede negatife düşerken (`-1.04`) yavaş trend (`IC +0.0624`, ciro `0.94`) **`+2.57`** ile artıda kalır |
| **04** | [`04_double_vol_norm_paradox.py`](examples/04_double_vol_norm_paradox.py) | Düz/sakin bacakta tabansız Ters-Vol vs Eşit `1/K` | Eşit `1/K` **`+1.527`** net Sharpe üretirken; tabansız `InvVol` sakin bacağa **`%52.7`** sermaye yığarak **`+0.452`**'ye çöker |
| **05** | [`05_blind_funding_squeeze_trap.py`](examples/05_blind_funding_squeeze_trap.py) | Körlemesine aşırı negatif funding shortlamak vs trend teyidi | Kör carry shortları squeeze ile sıfırlanır (`-%100.0`, en kötü bar `-%30.76`, `DSR=0.0`); trend teyitli carry shortları korunur (`en kötü bar -%8.76`, `DSR=1.0`, Eşli DM `t=12.612, p≈0`) |
| **06** | [`06_rough_path_shock_detection.py`](examples/06_rough_path_shock_detection.py) | Asenkron 2. dereceden Lévy Alanı + Stiefel şok detektörü | **3/3** stilize gerçek geçer (`basıklık=16.68`, `kaldıraç=-0.233`); nedensel Rough-Path detektörü sakin rejimde **`%1.78`** yanlış alarmla kaskadın **`%92.7`**'sini yakalar (`tepe z=19.1`) |
| **07** | [`07_ephemeral_correlation_noise.py`](examples/07_ephemeral_correlation_noise.py) | Geçici lead-lag gürültüsü & "Korelasyon Pusulası" elemesi/hedge | Sahte lead-lag (`IS +0.0426 -> OOS -0.0829`) sıralayıcı OOS Sharpe'ını **`+2.546`**'dan **`-10.664`**'e çeker (`DM t=+6.461`); korelasyonlu liderleri elemek Sharpe'ı düşürür (`+1.006 -> +0.776`), short korelasyon hedge'i `+0.793`'e indirir |
| **08** | [`08_destructive_horizon_soup.py`](examples/08_destructive_horizon_soup.py) | Tek potada toplamsal zaman-ufku "çorbası" vs ortogonal cepler | Düşüşlerde yavaş geri çekilme ile hızlı akış negatif korelasyonludur (`-0.4849`): yalnız yavaş omurga **`+1.768`** Sharpe üretirken toplamsal çorba **`-0.924`**'e, akış-vetolu geri çekilme **`-1.487`**'ye çöker; ortogonal cepler **`+4.457`**'ye çıkar (`DM p=0.000554`) |
| **09** | [`09_early_breakeven_and_pyramid_trap.py`](examples/09_early_breakeven_and_pyramid_trap.py) | Erken başabaş boğması, dar kâr-al & konveks piramit tuzağı | Geniş kuyruk tabanı **`+%69.4`** (`MaxDD -%39.1`, `SR +0.452`) üretir; erken `+%0.5` başabaş **`+%20.4`**'e düşer (`MaxDD -%42.6`); dar TP **`+%6.6`**'da tıkanır; uzamış fiyata `2x` piramit MaxDD'yi **`-%72.0`**'a fırlatır |
| **10** | [`10_waterfall_short_and_sigmoid_deadzone.py`](examples/10_waterfall_short_and_sigmoid_deadzone.py) | Kör şelale shortları & kalibresiz sigmoid ölü bölgesi | 3-bar şelale düşüşlerini shortlamak **`%30.6`** kazanma oranı ve **`-%74.35`** net getiri verir; normalize edilmemiş `w^T f` + `mean(r)` ödülü kapıyı **`[0.374, 0.523]`** içine kilitler ve barların **`%96.8`**'ini `< 1.0x` baskılar (ort `0.928x`) vs nedensel z-skoru **`[0.028, 0.960]`** |

---

## 📦 Araç Kiti Mimarisi (`src/quant_autopsy/`)

| Modül | Sağladığı Yetenekler |
|---|---|
| [`validation.py`](src/quant_autopsy/validation.py) | `causal_expanding_median`, `check_temporal_truncation`, `survivorship_mtm_step`, `filter_finite_scores`, `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `paired_dm_test`, `negative_control_gate`, `benjamini_hochberg_fdr` |
| [`calibration.py`](src/quant_autopsy/calibration.py) | `crps_empirical`, `empirical_interval_coverage`, `stylized_facts_audit` (kalın kuyruk, vol kümelenmesi, kaldıraç etkisi), `bates_jump_stripped_variance`, `projected_ascent_with_feasibility`, `uncalibrated_kelly_fraction` |
| [`court.py`](src/quant_autopsy/court.py) | `ExecutionCourt`, `ExecutionConfig` (VIP0 Taker/Maker, spread, gecikme, `symmetric_exit_shield`), `friction_breakeven_sweep` |
| [`allocation.py`](src/quant_autopsy/allocation.py) | `cross_sectional_zscore` (`NaN` maske korumalı), `inverse_vol_weights` (`min_vol_floor` + kaplı simpleks), saf-NumPy `spinu_erc_weights`, `qlike_eigen_shrink_cov`, `apply_no_trade_band`, `portfolio_turnover` |
| [`shock_detector.py`](src/quant_autopsy/shock_detector.py) | Saf-NumPy 2. dereceden üstel yol imzası + antisimetrik **Lévy Alanı** + **Stiefel ortogonal artık** `RoughShockDetector` |
| [`simulator.py`](src/quant_autopsy/simulator.py) | Deterministik sentetik piyasa üreteçleri (mikroyapı tick akışı, delist içeren kesitsel panel, funding short squeeze, CAS tarzı flash-crash kaskadı) |

---

## 📖 Saha Notları: 22 Sessiz Tuzak

Kapsamlı post-mortem el kitabını okuyun:
- 🇹🇷 **[1 Dolar Riske Atmadan Önceki 22 Sessiz Tuzak (Türkçe)](docs/QUANT_LESSONS_TR.md)**
- 🇬🇧 **[22 Silent Traps Before Risking $1 (English)](docs/QUANT_LESSONS_EN.md)**

Kodda ve dokümanlarda öne çıkan başlıklar:
1. **Çizmek ≠ Sermaye Onaylamak** — dağılım yelpazesi her zaman çizilebilir; ancak örneklem-dışı ampirik kapsama ve proper CRPS geçmeden `0.0` sermaye ayrılır.
2. **Negatif Kontrol Disiplini** — seçiciniz saf beyaz gürültüde bile kural terfi ettiriyorsa (`FPR = %47.5`), gürültüye aşırı uyum vardır.
3. **Sıçrama Varyansı Çift-Sayımı** — ham seriden $\theta = \mathrm{ort}(r^2)$ hesaplayıp üstüne sıçrama terimi eklemek varyansı iki kez sayar.
4. **Optimizatörün Sessizce `1/N`'e Düşmesi** — kapasite uçurumunda `-inf > -inf` koşulu kırılır ve doğrulanmamış eşit ağırlık "optimal" diye döner.
5. **Düz Kitap ve Çift Volatilite Normalizasyonu** — sakin bacaklarda varyans riskin değil hareketsizliğin ölçüsüdür.
6. **Toplamsal Olmayan Zaman Ölçekleri** — negatif dip akışını yavaş geri çekilmeyle toplamak iki sinyali de iptal eder; uyumsuz yarılanma ömürlerini ortogonal ceplerde tutun.
7. **Yön Seçici Değil Risk Freni Olarak Korelasyon** — korelasyonlu sektör liderlerini elemek kazananları bırakıp zayıf takipçileri seçtirir.
8. **Kalibresiz Kapı Ölü Bölgeleri** — logitleri nedensel kayan z-skoru ile normalize edin ve sağa çarpık getirilerden ham `mean(r)` çıkarmaktan kaçının.

---

## ⚡ Hızlı Başlangıç

```bash
git clone https://github.com/7mertyavuz/quant-autopsy.git
cd quant-autopsy
pip install -e ".[dev]"

# Tüm test paketini çalıştır (26 birim + duman testi)
pytest tests/ -ra

# 10 otopsinin tamamını tek seferde koştur
PYTHONPATH=src:examples python examples/run_all.py

# Tekil bir otopsiyi incele
PYTHONPATH=src python examples/01_hft_taker_trap.py
PYTHONPATH=src python examples/06_rough_path_shock_detection.py
```

---

## 🤝 Katkı ve Lisans

Yeni yeniden üretilebilir negatif-sonuç vaka çalışmaları (rejim kırılmaları, opsiyon skew yanılsamaları, borçlanma maliyeti asimetrisi, likidite şelaleleri) veya nedensel doğrulama kapıları ekleyen PR'lara açıktır.

**MIT Lisansı** ile lisanslanmıştır — bkz. [LICENSE](LICENSE).
