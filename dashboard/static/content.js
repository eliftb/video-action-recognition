/* Long-form content: architectures, prepared questions and answers, references. */

const CONTENT = {
  kinetics: {
    tr: "Kinetics-400 (Kay ve ark., 2017) YouTube'dan alınmış yaklaşık 10 saniyelik kliplerden oluşur: yaklaşık 240 bin eğitim ve 20 bin doğrulama videosu, 400 insan eylemi (müzik aleti çalmak, spor, ev işleri, insan–insan etkileşimleri). Buradaki dört model de bu veri setinde eğitilmiş hazır ağırlıklarla çalışıyor, bu yüzden aynı 400 sınıfı paylaşıyorlar ve tahminleri birebir karşılaştırılabiliyor. Canlı moddaki beşinci model Kinetics-600 ile eğitildi; \"waving hand\" gibi günlük hareketler yalnızca orada var.",
    en: "Kinetics-400 (Kay et al., 2017) is made of roughly 10-second YouTube clips: about 240k training and 20k validation videos covering 400 human actions (playing instruments, sports, household tasks, person–person interactions). All four models here use pretrained weights from this dataset, so they share the same 400 classes and their predictions can be compared one to one. The fifth model in live mode was trained on Kinetics-600, which has everyday gestures such as \"waving hand\".",
  },

  arch: {
    i3d: {
      paper: "Carreira & Zisserman, CVPR 2017",
      family: { tr: "Şişirilmiş 2B→3B CNN", en: "Inflated 2D→3D CNN" },
      idea: {
        tr: "ImageNet'te eğitilmiş bir 2B ağın her k×k filtresi zaman ekseninde t kez kopyalanıp t'ye bölünerek t×k×k'lık 3B filtreye dönüştürülür (\"inflation\"). Böylece 3B ağ, görüntü bilgisini sıfırdan öğrenmek yerine 2B ağdan devralır. Burada ResNet-50 tabanlı sürüm kullanılıyor.",
        en: "Every k×k filter of an ImageNet-trained 2D network is repeated t times along time and divided by t, giving a t×k×k 3D filter (\"inflation\"). The 3D network so inherits image knowledge instead of learning it from scratch. This is the ResNet-50 based variant.",
      },
      flow: { tr: ["8 kare × 224²", "3B ResNet-50 (şişirilmiş)", "Uzay-zaman ortalama havuzlama", "FC → 400 sınıf"], en: ["8 frames × 224²", "3D ResNet-50 (inflated)", "Space-time average pooling", "FC → 400 classes"] },
      pros: { tr: ["En hızlı ve en küçük model", "Basit, iyi bilinen mimari", "ImageNet ön bilgisiyle verimli başlangıç"], en: ["Fastest and smallest model", "Simple, well-known architecture", "Efficient start from ImageNet knowledge"] },
      cons: { tr: ["Kısa zaman bağlamı (8 kare)", "En düşük doğruluk", "Hareketi yalnızca yerel 3B evrişimlerle görür"], en: ["Short temporal context (8 frames)", "Lowest accuracy", "Sees motion only through local 3D convolutions"] },
    },
    slowfast: {
      paper: "Feichtenhofer et al., ICCV 2019",
      family: { tr: "İki yollu 3B CNN", en: "Two-pathway 3D CNN" },
      idea: {
        tr: "İki paralel yol: Yavaş yol az kareyle (8) ama çok kanalla görünüşü (ne var?), Hızlı yol α=4 kat daha çok kareyle (32) ama ~1/8 kanalla hareketi (ne oluyor?) öğrenir. Yanal bağlantılar hızlı yoldaki hareket bilgisini yavaş yola taşır. Fikir, primatların görme sistemindeki P ve M hücrelerinden esinlenir.",
        en: "Two parallel pathways: the Slow pathway sees few frames (8) with many channels and learns appearance (what is there?), the Fast pathway sees α=4× more frames (32) with ~1/8 of the channels and learns motion (what is happening?). Lateral connections feed motion from the fast to the slow pathway. The idea is inspired by the P and M cells of the primate visual system.",
      },
      flow: { tr: ["32 kare × 256²", "Yavaş: 8 kare · Hızlı: 32 kare", "Yanal bağlantılar", "Birleştir → FC → 400"], en: ["32 frames × 256²", "Slow: 8 frames · Fast: 32 frames", "Lateral connections", "Concat → FC → 400"] },
      pros: { tr: ["Hareket için ayrı, ucuz bir yol", "CNN'ler içinde en iyi hız/doğruluk dengesi", "Hızlı hareketleri yoğun örnekleme ile yakalar"], en: ["A separate, cheap pathway for motion", "Best speed/accuracy balance among the CNNs", "Dense sampling catches fast motion"] },
      cons: { tr: ["32 kare × 256² giriş: ön işleme ve bellek maliyeti", "İki yol, daha karmaşık uygulama", "Zaman bağlamı ~2 s ile sınırlı"], en: ["32 frames × 256² input: preprocessing and memory cost", "Two pathways, more complex to implement", "Temporal context limited to ~2 s"] },
    },
    timesformer: {
      paper: "Bertasius, Wang & Torresani, ICML 2021",
      family: { tr: "ViT, bölünmüş uzay-zaman dikkati", en: "ViT, divided space-time attention" },
      idea: {
        tr: "Evrişim yok: her kare 16×16 yamalara bölünür (8 kare × 196 yama = 1568 token). Her blokta önce zaman dikkati (aynı konumdaki yama, diğer karelerde) sonra uzay dikkati (aynı karedeki yamalar) uygulanır. Bu \"bölünmüş\" dikkat, tüm tokenlar arasındaki ortak dikkate göre çok daha ucuzdur.",
        en: "No convolutions: every frame is cut into 16×16 patches (8 frames × 196 patches = 1568 tokens). Each block first applies temporal attention (the same position in the other frames), then spatial attention (patches within the frame). This \"divided\" attention is much cheaper than joint attention over all tokens.",
      },
      flow: { tr: ["8 kare × 224² (adım 32)", "16×16 yama → 1568 token", "12 blok: zaman ⟶ uzay dikkati", "[CLS] → 400"], en: ["8 frames × 224² (stride 32)", "16×16 patches → 1568 tokens", "12 blocks: time ⟶ space attention", "[CLS] → 400"] },
      pros: { tr: ["En uzun zaman bağlamı (8,5 s) sadece 8 kareyle", "Küresel dikkat: uzak kareleri doğrudan ilişkilendirir", "Tek klipte en yüksek ölçülen doğruluk"], en: ["Longest temporal context (8.5 s) with only 8 frames", "Global attention relates distant frames directly", "Highest measured single-clip accuracy"] },
      cons: { tr: ["En çok parametre (121 M)", "Seyrek kareler hızlı hareketi kaçırabilir", "Dikkat maliyeti token sayısıyla karesel artar"], en: ["Most parameters (121 M)", "Sparse frames can miss fast motion", "Attention cost grows quadratically with tokens"] },
    },
    videomae: {
      paper: "Tong et al., NeurIPS 2022",
      family: { tr: "ViT, maskeli otokodlayıcı ön eğitimi", en: "ViT, masked-autoencoder pretraining" },
      idea: {
        tr: "Ön eğitimde video yamalarının %90'ı \"tüp\" şeklinde (tüm karelerde aynı konum) gizlenir ve ağ eksik pikselleri geri üretmeye çalışır. Bu, etiket gerektirmeyen (öz-denetimli) ve veri açısından verimli bir ön eğitimdir. Ardından Kinetics-400 etiketleriyle ince ayar yapılır. 2×16×16'lık tüpler: 16 kare → 8×14×14 = 1568 token, ortak uzay-zaman dikkati.",
        en: "During pretraining 90% of the video patches are hidden as \"tubes\" (the same position in every frame) and the network learns to reconstruct the missing pixels. This is label-free (self-supervised) and data-efficient. It is then fine-tuned on Kinetics-400 labels. 2×16×16 tubelets: 16 frames → 8×14×14 = 1568 tokens, joint space-time attention.",
      },
      flow: { tr: ["16 kare × 224² (adım 4)", "2×16×16 tüp → 1568 token", "12 blok ortak uzay-zaman dikkati", "Ortalama → 400"], en: ["16 frames × 224² (stride 4)", "2×16×16 tubes → 1568 tokens", "12 blocks of joint space-time attention", "Mean → 400"] },
      pros: { tr: ["Yayınlanan en yüksek doğruluk (%80,9)", "Etiketsiz videoyla öğrenebilen ön eğitim", "Ortak dikkat: her token diğer hepsine bakar"], en: ["Highest published accuracy (80.9%)", "Pretraining that learns from unlabelled video", "Joint attention: every token sees all others"] },
      cons: { tr: ["Burada en yavaş model", "Daha düşük güven skorları (daha \"yumuşak\" dağılım)", "Ön eğitim çok pahalı (burada yapılmadı)"], en: ["Slowest model here", "Lower confidence scores (softer distributions)", "Pretraining is very expensive (not done here)"] },
    },
    "timesformer-k600": {
      paper: "Bertasius, Wang & Torresani, ICML 2021",
      family: { tr: "ViT, bölünmüş dikkat (Kinetics-600)", en: "ViT, divided attention (Kinetics-600)" },
      idea: {
        tr: "TimeSformer ile aynı mimari, ama 600 sınıflı Kinetics-600 ile eğitildi. \"waving hand\" gibi kamera karşısında sık görülen hareketleri içerdiği için canlı moda eklendi. Sınıf kümesi farklı olduğundan karşılaştırmaya ve topluluğa katılmaz.",
        en: "Same architecture as TimeSformer, trained on the 600-class Kinetics-600. Added to live mode because it covers gestures common in front of a camera, such as \"waving hand\". It has a different label set, so it is left out of the comparison and the ensemble.",
      },
      pros: { tr: ["600 sınıf, günlük el hareketleri", "Canlı demoda daha anlamlı etiketler"], en: ["600 classes, everyday hand gestures", "More meaningful labels in the live demo"] },
      cons: { tr: ["Kinetics-400 ile doğrudan karşılaştırılamaz"], en: ["Not directly comparable with Kinetics-400 models"] },
    },
  },

  flow: [
    { page: "overview", time: "0:00–0:45", title: { tr: "Problem ve veri", en: "Problem and data" }, text: { tr: "Videoda eylem tanıma neden görüntü sınıflandırmadan zor: hareket ve zaman. Kinetics-400.", en: "Why video is harder than images: motion and time. Kinetics-400." } },
    { page: "architectures", time: "0:45–1:45", title: { tr: "Dört mimari", en: "Four architectures" }, text: { tr: "I3D şişirme, SlowFast iki yol, TimeSformer bölünmüş dikkat, VideoMAE maskeli ön eğitim.", en: "I3D inflation, SlowFast two pathways, TimeSformer divided attention, VideoMAE masked pretraining." } },
    { page: "analyze", time: "1:45–3:00", title: { tr: "Canlı analiz", en: "Live analysis" }, text: { tr: "Bir video seç, analiz et: tahminler, uzlaşma, modellerin gördüğü kareler, zaman çizelgesi.", en: "Pick a video and analyse: predictions, consensus, the frames each model sees, timeline." } },
    { page: "explain", time: "3:00–3:45", title: { tr: "Model neye bakıyor?", en: "What does the model look at?" }, text: { tr: "Okluzyon haritası ve hareket testi (kareleri karıştır / tek kare).", en: "Occlusion map and motion test (shuffle frames / single frame)." } },
    { page: "accuracy", time: "3:45–4:45", title: { tr: "Ölçülen doğruluk", en: "Measured accuracy" }, text: { tr: "1000 videoda top-1/top-5, güven aralıkları, anlamlılık, kalibrasyon.", en: "Top-1/top-5 on 1000 videos, confidence intervals, significance, calibration." } },
    { page: "performance", time: "4:45–5:30", title: { tr: "Hız–doğruluk dengesi", en: "Speed–accuracy trade-off" }, text: { tr: "Gecikme, bellek, Pareto cephesi. Hangisini ne zaman seçerdim?", en: "Latency, memory, Pareto front. Which one would I pick when?" } },
    { page: "live", time: "5:30–6:00", title: { tr: "Gerçek zamanlı", en: "Real time" }, text: { tr: "Kamera ya da döngüdeki bir video ile kayan pencere.", en: "Sliding window over a camera or a looping video." } },
  ],

  files: [
    ["actionrec/config.py", { tr: "Model tanımları: kare sayısı, adım, kırpma, normalizasyon, yayınlanan doğruluk", en: "Model specs: frames, stride, crop, normalisation, published accuracy" }],
    ["actionrec/video.py", { tr: "Video okuma, klip indeksleri, URL/YouTube indirme", en: "Decoding, clip indices, URL/YouTube download" }],
    ["actionrec/preprocess.py", { tr: "Ortak ön işleme (GPU'da)", en: "Shared preprocessing (on the GPU)" }],
    ["actionrec/models.py", { tr: "Dört modeli tek arayüzde toplayan ActionRecognizer", en: "ActionRecognizer: one interface for all models" }],
    ["actionrec/analysis.py", { tr: "Zaman çizelgesi, hareket testi, okluzyon, değerlendirme istatistikleri", en: "Timeline, motion test, occlusion, evaluation statistics" }],
    ["actionrec/imageproc.py", { tr: "Ön işleme adımları, Sobel/Canny, kare farkı, optik akış, öğrenilmiş filtreler", en: "Preprocessing steps, Sobel/Canny, frame difference, optical flow, learned filters" }],
    ["actionrec/benchmark.py", { tr: "Gecikme, verim, bellek ölçümü", en: "Latency, throughput, memory" }],
    ["actionrec/live.py", { tr: "Kayan pencere, arka plan iş parçacığı, yumuşatma", en: "Sliding window, worker thread, smoothing" }],
    ["dashboard/", { tr: "Bu arayüz: FastAPI sunucusu + statik sayfa", en: "This dashboard: FastAPI server + static page" }],
    ["evaluate.py", { tr: "Etiketli videolarda top-1/top-5 ve video başına olasılıklar", en: "Top-1/top-5 and per-video probabilities on labelled videos" }],
    ["tests/", { tr: "Ağırlık, GPU ve kamera gerektirmeyen testler (CI)", en: "Tests without weights, GPU or camera (CI)" }],
  ],

  limits: {
    tr: [
      "Eğitim yapılmadı: tüm modeller hazır Kinetics ağırlıklarıyla çalışıyor. Proje çıkarım, karşılaştırma ve değerlendirme üzerine.",
      "Doğruluk, 19.8 bin doğrulama videosunun 1000'lik bir parçasında ve tek merkez klipte ölçüldü (yaklaşık ±3 puan belirsizlik).",
      "Kapalı küme: model her zaman 400 sınıftan birini seçer, \"hiçbiri\" diyemez.",
      "Kinetics sahne yanlılığı içerir; modeller hareket yerine ortam/nesneye dayanabilir (Açıklanabilirlik sayfasında test ediliyor).",
      "Hız ölçümleri bu dizüstü GPU'ya (RTX 4060 Laptop) özgü; batch 1, fp32.",
      "Uzun videolar arayüzde ilk 30 saniyeye kırpılır ve kısa kenarı 360 px'e küçültülür (bellek için).",
    ],
    en: [
      "No training: every model runs with pretrained Kinetics weights. The project is about inference, comparison and evaluation.",
      "Accuracy is measured on a 1000-video part of the 19.8k validation videos with one centre clip (about ±3 points of uncertainty).",
      "Closed set: a model always picks one of its 400 classes and cannot say \"none\".",
      "Kinetics has scene bias; models may rely on scene or objects instead of motion (tested on the Explainability page).",
      "Speed numbers are specific to this laptop GPU (RTX 4060 Laptop); batch 1, fp32.",
      "Long videos are cut to the first 30 seconds in the dashboard and downscaled to a 360 px short side (to save memory).",
    ],
  },

  sources: [
    'Carreira & Zisserman. <i>Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset.</i> CVPR 2017.',
    'Feichtenhofer, Fan, Malik, He. <i>SlowFast Networks for Video Recognition.</i> ICCV 2019.',
    'Bertasius, Wang, Torresani. <i>Is Space-Time Attention All You Need for Video Understanding?</i> ICML 2021.',
    'Tong, Song, Wang, Wang. <i>VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training.</i> NeurIPS 2022.',
    'Kay et al. <i>The Kinetics Human Action Video Dataset.</i> arXiv:1705.06950, 2017.',
    'Zeiler & Fergus. <i>Visualizing and Understanding Convolutional Networks.</i> ECCV 2014 (occlusion sensitivity).',
    'Guo et al. <i>On Calibration of Modern Neural Networks.</i> ICML 2017 (ECE, reliability diagrams).',
'Farnebäck. <i>Two-Frame Motion Estimation Based on Polynomial Expansion.</i> SCIA 2003 (optical flow).',
    'Choi et al. <i>Why Can\'t I Dance in the Mall? Learning to Mitigate Scene Bias in Action Recognition.</i> NeurIPS 2019.',
    '<a href="https://github.com/facebookresearch/pytorchvideo" target="_blank">PyTorchVideo model zoo</a> · <a href="https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics" target="_blank">MCG-NJU/videomae-base-finetuned-kinetics</a> · <a href="https://huggingface.co/facebook/timesformer-base-finetuned-k400" target="_blank">facebook/timesformer-base-finetuned-k400</a>',
  ],

  /* Prepared answers. `a` functions receive live numbers from the dashboard. */
  faq: [
    // --- method
    { cat: "method", page: "analyze",
      q: { tr: "Bir video modele nasıl veriliyor? Neden her model farklı sayıda kare görüyor?", en: "How is a video fed to a model? Why does each model see a different number of frames?" },
      a: {
        tr: (d) => `<p>Video karelere açılır, her model kendi eğitim ayarındaki gibi <b>T kare, s kare aralıkla</b> ortadan bir klip alır: SlowFast 32×2, VideoMAE 16×4, TimeSformer 8×32, I3D 8×8. Kısa kenar yeniden boyutlandırılır, ortadan kare kırpılır (224 ya da 256 px) ve modelin eğitildiği ortalama/sapma ile normalize edilir.</p><p>Bu sayılar keyfi değil; her ağırlık bu ayarlarla eğitildiği için onlara uymak gerekiyor. Sonuç olarak modeller videonun farklı uzunluklarını görür: üç model ~2,1 s, TimeSformer ise 8,5 s. <a href="#analyze">Video Analizi</a> sayfasındaki "Modellerin gördüğü kareler" bölümü bunu gösteriyor.</p>`,
        en: (d) => `<p>The video is decoded and each model takes one centre clip of <b>T frames, s frames apart</b>, as in its training setup: SlowFast 32×2, VideoMAE 16×4, TimeSformer 8×32, I3D 8×8. The short side is resized, a square centre crop is taken (224 or 256 px), and it is normalised with the mean/std the model was trained with.</p><p>These numbers are not arbitrary: each checkpoint was trained with them, so the input has to match. As a result the models see different lengths of video: three models ~2.1 s, TimeSformer 8.5 s. The "Frames each model sees" section on the <a href="#analyze">Video analysis</a> page shows this.</p>`,
      } },
    { cat: "method",
      q: { tr: "Neden tek klip ve merkez kırpma? Makaleler neden 30 görünüm kullanıyor?", en: "Why one clip and a centre crop? Why do papers use 30 views?" },
      a: {
        tr: () => `<p>Makalelerdeki sonuçlar çok görünümlü testten gelir: video boyunca birkaç klip × birkaç uzaysal kırpma alınır ve tahminlerin ortalaması kullanılır (SlowFast/I3D için 10×3 = 30 görünüm, TimeSformer için 1×3). Bu doğruluğu birkaç puan artırır ama maliyeti 30 kat yükseltir.</p><p>Bu proje gerçek zamanlı ve etkileşimli kullanımı hedeflediği için tek klip kullanıyor. Ölçülen ve yayınlanan sonuçlar arasındaki farkın ana nedeni bu ve fark en çok 30 görünümle raporlanan iki CNN'de görülüyor.</p>`,
        en: () => `<p>Paper results come from multi-view testing: several clips across the video × several spatial crops, with the predictions averaged (10×3 = 30 views for SlowFast/I3D, 1×3 for TimeSformer). That adds a few points of accuracy and costs 30× more compute.</p><p>This project targets real-time, interactive use, so it uses one clip. That is the main reason for the gap between measured and published numbers, and the gap is largest for the two CNNs, which are reported with 30 views.</p>`,
      } },
    { cat: "method", page: "performance",
      q: { tr: "Hız nasıl ölçüldü? Sayılar güvenilir mi?", en: "How was speed measured? Are the numbers reliable?" },
      a: {
        tr: (d) => `<p>Her model için önce 3 ısınma çalıştırması yapılıp atılıyor (cuDNN ayarı ve CUDA başlatması sonucu bozmasın diye). Sonra N çalıştırmanın ortalaması ve standart sapması alınıyor. GPU asenkron çalıştığı için her ölçümden önce ve sonra <code>torch.cuda.synchronize()</code> çağrılıyor; yoksa ölçülen süre sadece işin kuyruğa eklenme süresi olurdu.</p><p>İki süre raporlanıyor: <b>forward</b> (yalnız ağ) ve <b>uçtan uca</b> (ön işleme + ağ). Batch 1, fp32. Bellek: ağırlıklar + bir klip sırasında GPU'da oluşan ek tepe bellek. Örnek: I3D ${d.fmt(d.b.i3d.end_to_end_ms, 1)} ms, VideoMAE ${d.fmt(d.b.videomae.end_to_end_ms, 1)} ms.</p>`,
        en: (d) => `<p>Each model first gets 3 warm-up runs that are discarded (so cuDNN autotuning and CUDA initialisation do not skew the result), then the mean and standard deviation of N runs are taken. Because the GPU is asynchronous, <code>torch.cuda.synchronize()</code> is called before and after each measurement; otherwise we would only time how long it takes to queue the work.</p><p>Two times are reported: <b>forward</b> (network only) and <b>end-to-end</b> (preprocessing + network). Batch 1, fp32. Memory: weights + the extra peak GPU memory while running one clip. Example: I3D ${d.fmt(d.b.i3d.end_to_end_ms, 1)} ms, VideoMAE ${d.fmt(d.b.videomae.end_to_end_ms, 1)} ms.</p>`,
      } },
    { cat: "method",
      q: { tr: "Neden bazı modeller ImageNet, bazıları Kinetics ortalamasıyla normalize ediliyor?", en: "Why are some models normalised with ImageNet and others with Kinetics statistics?" },
      a: {
        tr: () => `<p>Her model eğitilirken hangi ortalama/standart sapma kullanıldıysa çıkarımda da aynısı kullanılmalı; aksi halde giriş dağılımı kayar ve doğruluk düşer. VideoMAE ImageNet istatistikleriyle (0,485/0,456/0,406), PyTorchVideo modelleri ve TimeSformer ise Kinetics istatistikleriyle (0,45/0,225) eğitildi. Bu değerler <code>actionrec/config.py</code> içinde her model için ayrı tutuluyor.</p>`,
        en: () => `<p>Inference must use the same mean/std that was used in training, otherwise the input distribution shifts and accuracy drops. VideoMAE was trained with ImageNet statistics (0.485/0.456/0.406), the PyTorchVideo models and TimeSformer with Kinetics statistics (0.45/0.225). The values are kept per model in <code>actionrec/config.py</code>.</p>`,
      } },
    { cat: "method", page: "imageproc",
      q: { tr: "Bu projenin görüntü işlemeyle ilişkisi ne?", en: "How does this project relate to image processing?" },
      a: {
        tr: () => `<p>Videoda eylem tanıma, görüntü işlemenin zaman boyutuna genişletilmiş hâlidir ve her adımda klasik görüntü işleme var. <b>Ön işleme:</b> BGR→RGB renk dönüşümü, bilineer enterpolasyonla yeniden boyutlandırma, merkez kırpma ve kanal bazında normalizasyon. <b>Evrişim:</b> Sobel gibi 3×3 filtrelerle yapılan işlemin aynısı CNN'lerin temelidir; I3D ve SlowFast filtreyi zamanda da kaydıran 3B evrişim kullanır. <b>Hareket:</b> kare farkı ve optik akış gibi klasik yöntemlerin yakaladığı hareketi, 3B ağlar öğrenilmiş filtrelerle yakalar.</p><p><a href="#imageproc">Görüntü işleme</a> sayfası bunu somut gösteriyor: bir karenin modele girene kadarki her adımı ve histogramı, Sobel/Canny kenar haritaları, kare farkı ve optik akış, ve ağın ilk katmanında öğrendiği filtreler. Bu filtrelerin çoğu elle tasarlanan kenar ve renk filtrelerine benziyor. I3D'nin 64 filtresinin büyük kısmı ağırlığını orta karede topluyor, yani 2B görüntü filtresi gibi çalışıyor; yalnızca bir kısmı gerçek hareket dedektörü. SlowFast'ın yavaş yolu ise ilk katmanda tamamen 2B (1×7×7) filtre kullanıyor.</p>`,
        en: () => `<p>Video action recognition is image processing extended along time, and every step uses classic image processing. <b>Preprocessing:</b> BGR→RGB colour conversion, resizing with bilinear interpolation, centre cropping and per-channel normalisation. <b>Convolution:</b> the same operation as with 3×3 filters like Sobel is the basis of CNNs; I3D and SlowFast use 3D convolution, which also slides the filter in time. <b>Motion:</b> what classic methods like frame differencing and optical flow capture, 3D networks capture with learned filters.</p><p>The <a href="#imageproc">Image processing</a> page shows this concretely: every step a frame takes before the model with its histogram, Sobel/Canny edge maps, frame difference and optical flow, and the filters the network learned in its first layer. Most of these look like hand-designed edge and colour filters. Most of I3D's 64 filters keep their weight on the middle frame, i.e. act like 2D image filters; only some are real motion detectors. SlowFast's slow pathway uses purely 2D (1×7×7) filters in its first layer.</p>`,
      } },
    // --- results
    { cat: "results", page: "accuracy",
      q: { tr: "Ölçülen doğruluk neden yayınlanandan düşük?", en: "Why is the measured accuracy lower than the published one?" },
      a: {
        tr: (d) => `<p>Üç nedeni var. (1) <b>Tek klip, tek kırpma</b>: yayınlanan sayılar 3–30 görünümün ortalaması. Fark en çok 30 görünümle raporlanan CNN'lerde (SlowFast ${d.top1.slowfast} vs %76,9; I3D ${d.top1.i3d} vs %73,3), en az 3 görünümle raporlanan TimeSformer'da (${d.top1.timesformer} vs %77,9). (2) <b>Alt küme</b>: 1000 video, 400 sınıfın ${d.ev ? d.ev.num_classes : 360}'ı; bu ±${d.margin} puanlık örnekleme belirsizliği getiriyor. (3) <b>Veri farkı</b>: Kinetics videoları YouTube'dan zamanla siliniyor, elimizdeki kopya orijinal değerlendirme kümesiyle birebir aynı değil.</p>`,
        en: (d) => `<p>Three reasons. (1) <b>One clip, one crop</b>: published numbers average 3–30 views. The gap is largest for the CNNs reported with 30 views (SlowFast ${d.top1.slowfast} vs 76.9%; I3D ${d.top1.i3d} vs 73.3%) and smallest for TimeSformer, reported with 3 (${d.top1.timesformer} vs 77.9%). (2) <b>Subset</b>: 1000 videos, ${d.ev ? d.ev.num_classes : 360} of the 400 classes, which gives ±${d.margin} points of sampling uncertainty. (3) <b>Data drift</b>: Kinetics videos disappear from YouTube over time, so the copy used here is not identical to the original evaluation set.</p>`,
      } },
    { cat: "results", page: "accuracy",
      q: { tr: "VideoMAE ile TimeSformer arasındaki fark anlamlı mı?", en: "Is the difference between VideoMAE and TimeSformer significant?" },
      a: {
        tr: (d) => `<p>Hayır. Aynı 1000 video üzerinde iki modeli karşılaştırırken doğru test <b>McNemar testi</b>: sadece modellerden birinin doğru, diğerinin yanlış bildiği videolara bakar. VideoMAE–TimeSformer için p = ${d.p_vt}; 0,05'in üstünde olduğu için fark istatistiksel olarak anlamlı değil, bu iki model bu veride berabere. SlowFast–I3D farkı ise anlamlı (p ${d.p_si}). Her modelin 95% Wilson güven aralığı Doğruluk sayfasındaki hata çubuklarında.</p>`,
        en: (d) => `<p>No. The right test for two models on the same 1000 videos is the <b>McNemar test</b>: it only looks at videos where exactly one of the two is right. For VideoMAE vs TimeSformer p = ${d.p_vt}; above 0.05, so the difference is not statistically significant and the two are tied on this data. The SlowFast vs I3D difference is significant (p ${d.p_si}). Each model's 95% Wilson interval is shown as error bars on the Accuracy page.</p>`,
      } },
    { cat: "results", page: "accuracy",
      q: { tr: "Güven skoru doğruluk demek mi? %72 emin olan model yanlış mı?", en: "Is the confidence score the accuracy? Is a model that is 72% sure wrong?" },
      a: {
        tr: (d) => `<p>Hayır. Güven skoru softmax olasılığıdır; iyi <b>kalibre</b> edilmiş bir modelde "%70 emin" dediği tahminlerin yaklaşık %70'i doğru çıkar. Bunu güvenilirlik diyagramı ve beklenen kalibrasyon hatası (ECE) ile ölçtüm. ${d.ev ? `ECE: SlowFast ${d.ece.slowfast}, VideoMAE ${d.ece.videomae}, TimeSformer ${d.ece.timesformer}, I3D ${d.ece.i3d}. VideoMAE'nin ortalama güveni ${d.conf.videomae}, ama doğruluğu ${d.top1.videomae}: yani <b>olduğundan az emin</b> görünüyor.` : ""}</p><p>VideoMAE'nin düşük güveninin muhtemel nedeni ince ayarda kullanılan mixup/cutmix ve etiket yumuşatma; bunlar olasılıkları bilerek yumuşatır. Yani ${d.ev ? "archery'de %72 güven" : "düşük güven"} zayıflık değil, farklı bir ölçek.</p>`,
        en: (d) => `<p>No. The confidence is a softmax probability; in a well <b>calibrated</b> model about 70% of the predictions made with "70% confidence" are correct. I measured this with reliability diagrams and the expected calibration error (ECE). ${d.ev ? `ECE: SlowFast ${d.ece.slowfast}, VideoMAE ${d.ece.videomae}, TimeSformer ${d.ece.timesformer}, I3D ${d.ece.i3d}. VideoMAE's mean confidence is ${d.conf.videomae} while its accuracy is ${d.top1.videomae}: it is <b>under-confident</b>.` : ""}</p><p>A likely reason for VideoMAE's low confidence is the mixup/cutmix and label smoothing used in its fine-tuning, which deliberately soften the probabilities. So a 72% score is a different scale, not a weakness.</p>`,
      } },
    { cat: "results", page: "accuracy",
      q: { tr: "Modelleri birleştirmek (ensemble) işe yarıyor mu?", en: "Does combining the models (ensemble) help?" },
      a: {
        tr: (d) => `<p>Dört modelin olasılıklarının ortalaması ${d.ev ? `top-1 <b>${d.top1.ensemble}</b>` : "ölçülebiliyor"}. ${d.ev ? `En az bir modelin doğru bildiği videoların oranı (oracle) ${d.oracle}, hepsinin doğru bildiği ${d.allright}.` : ""} Bu, modellerin farklı videolarda hata yaptığını gösterir: CNN ve transformer hataları kısmen birbirini tamamlıyor. Bedeli, dört modeli birden çalıştırmak (gecikmeler toplanır).</p>`,
        en: (d) => `<p>Averaging the four models' probabilities gives ${d.ev ? `top-1 <b>${d.top1.ensemble}</b>` : "a measurable result"}. ${d.ev ? `The share of videos at least one model gets right (oracle) is ${d.oracle}; all four are right on ${d.allright}.` : ""} So the models make mistakes on different videos: CNN and transformer errors partly complement each other. The cost is running all four (latencies add up).</p>`,
      } },
    { cat: "results", page: "accuracy",
      q: { tr: "Modeller en çok nerede hata yapıyor?", en: "Where do the models make the most mistakes?" },
      a: {
        tr: (d) => `<p>Hatalar çoğunlukla anlamca yakın sınıflar arasında: ${d.ev ? d.ev.confusions.slice(0, 4).map((c) => `<i>${c.true}</i> → <i>${c.predicted}</i>`).join(", ") : "benzer hareketler"}. Bunlar ince ayrımlar (aynı ortam, benzer hareket) ve çoğu zaman tek bir 2 saniyelik pencereden ayırt etmek gerçekten zor. Doğruluk sayfasında tüm modellerin yanıldığı videoları açıp izleyebilirsiniz; bir kısmında etiketin kendisi tartışmalı.</p>`,
        en: (d) => `<p>Mostly between semantically close classes: ${d.ev ? d.ev.confusions.slice(0, 4).map((c) => `<i>${c.true}</i> → <i>${c.predicted}</i>`).join(", ") : "similar motions"}. These are fine distinctions (same scene, similar motion) that are often genuinely hard to tell apart from one 2-second window. On the Accuracy page you can play the videos every model got wrong; for some of them the label itself is debatable.</p>`,
      } },
    // --- models
    { cat: "models", page: "explain",
      q: { tr: "Modeller gerçekten hareketi mi kullanıyor, yoksa tek kareye mi bakıyor?", en: "Do the models really use motion, or do they look at a single frame?" },
      a: {
        tr: () => `<p>Bunu <a href="#explain">Açıklanabilirlik</a> sayfasındaki hareket testiyle doğrudan sınıyorum. Aynı kareler dört şekilde veriliyor: orijinal, ters sırada, karıştırılmış ve tek karenin tekrarı (hiç hareket yok). Tek kare tahmini koruyorsa o videoda sahne/nesne ipucu yetiyor demektir (örn. okçulukta yay ve hedef). Karıştırınca tahmin çöküyorsa model kare sırasını, yani hareketi kullanıyor.</p><p>Kinetics'te birçok sınıf sahneden tanınabilir; bu literatürde bilinen bir "sahne yanlılığı" (Choi ve ark., 2019). Something-Something gibi veri setleri tam da bu yüzden hareketin şart olduğu şekilde tasarlandı.</p>`,
        en: () => `<p>I test this directly with the motion test on the <a href="#explain">Explainability</a> page. The same frames are given four ways: original, reversed, shuffled, and one frame repeated (no motion at all). If the single frame keeps the prediction, scene/object cues are enough for that video (e.g. bow and target in archery). If shuffling breaks it, the model uses frame order, i.e. motion.</p><p>Many Kinetics classes can be recognised from the scene; this is a known "scene bias" (Choi et al., 2019). Datasets such as Something-Something were designed so that motion is required.</p>`,
      } },
    { cat: "models", page: "explain",
      q: { tr: "Model görüntünün neresine bakıyor? Grad-CAM kullandın mı?", en: "Which part of the picture does the model look at? Did you use Grad-CAM?" },
      a: {
        tr: () => `<p>Okluzyon duyarlılığı kullandım (Zeiler & Fergus, 2014): görüntü 7×7 ızgaraya bölünür, her hücre tüm karelerde gri ile kapatılır ve en olası sınıfın ikinci sınıfa olan logit farkının (marj) ne kadar azaldığı ölçülür. Kırmızı bölgeler kapatılınca tahminin en çok zayıfladığı yerler. Olasılık yerine logit marjı kullanıyorum, çünkü %100 emin bir modelde olasılık doyar (float32'de hiç değişmez) ve harita boş çıkar.</p><p>Grad-CAM yerine bunu seçmemin nedeni: model-bağımsız. CNN'lerde ve transformer'larda aynı şekilde çalışıyor, gradyan ya da iç katman gerektirmiyor, bu yüzden dört modeli adil biçimde karşılaştırabiliyorum. Bedeli 7×7 = 49 ek ileri geçiş (GPU'da birkaç saniye).</p>`,
        en: () => `<p>I used occlusion sensitivity (Zeiler & Fergus, 2014): the picture is split into a 7×7 grid, each cell is greyed out in every frame, and I measure how much the top class's logit lead over the runner-up (the margin) shrinks. Red regions are where hiding the content weakens the prediction most. I use the logit margin rather than the probability because a 100% confident model saturates (in float32 it does not move at all) and the map would come out empty.</p><p>I chose it over Grad-CAM because it is model-agnostic: it works the same for CNNs and transformers and needs no gradients or internal layers, so all four models are compared fairly. The cost is 7×7 = 49 extra forward passes (a few seconds on the GPU).</p>`,
      } },
    { cat: "models", page: "architectures",
      q: { tr: "CNN ile Transformer tabanlı video modelleri arasındaki temel fark ne?", en: "What is the main difference between CNN and transformer video models?" },
      a: {
        tr: () => `<p><b>3B CNN'ler</b> (I3D, SlowFast) yerel uzay-zaman filtreleri kullanır; geniş bağlam ancak katman katman birikir. Yerellik güçlü bir ön varsayımdır, az veriyle iyi öğrenir ve hızlıdır. <b>Transformer'lar</b> (TimeSformer, VideoMAE) videoyu yamalara (token) böler ve dikkat ile her token'ı diğerleriyle ilk katmandan itibaren ilişkilendirir. Bu esnek ve uzun bağlamlıdır ama maliyet token sayısıyla karesel artar ve çok veri/ön eğitim ister. TimeSformer bunu bölünmüş dikkatle, VideoMAE ise öz-denetimli ön eğitimle çözüyor.</p>`,
        en: () => `<p><b>3D CNNs</b> (I3D, SlowFast) use local space-time filters; wide context only builds up layer by layer. Locality is a strong prior, learns well from less data and is fast. <b>Transformers</b> (TimeSformer, VideoMAE) split the video into patches (tokens) and use attention to relate every token to every other from the first layer. That is flexible and long-range, but cost grows quadratically with the number of tokens and needs lots of data or pretraining. TimeSformer addresses this with divided attention, VideoMAE with self-supervised pretraining.</p>`,
      } },
    { cat: "models", page: "architectures",
      q: { tr: "Neden bu dört model?", en: "Why these four models?" },
      a: {
        tr: () => `<p>Video tanımadaki dört ana fikri temsil ediyorlar: 2B bilgiyi 3B'ye taşıma (I3D), görünüş ve hareketi ayrı yollarla işleme (SlowFast), evrişim yerine uzay-zaman dikkati (TimeSformer) ve etiketsiz maskeli ön eğitim (VideoMAE). Dördü de aynı Kinetics-400 sınıflarını paylaştığı için aynı videoda birebir karşılaştırılabiliyor ve hepsinin halka açık, güvenilir ağırlıkları var.</p>`,
        en: () => `<p>They represent four main ideas in video recognition: carrying 2D knowledge into 3D (I3D), handling appearance and motion in separate pathways (SlowFast), space-time attention instead of convolution (TimeSformer), and label-free masked pretraining (VideoMAE). All four share the Kinetics-400 classes, so they can be compared one to one on the same video, and all have public, trusted weights.</p>`,
      } },
    { cat: "models", page: "performance",
      q: { tr: "Gerçek bir uygulama için hangisini seçerdin?", en: "Which one would you pick for a real application?" },
      a: {
        tr: (d) => `<p>Kısıta göre değişir. <b>Doğruluk önemliyse</b>: TimeSformer ya da VideoMAE (${d.top1.timesformer} / ${d.top1.videomae}, aralarında anlamlı fark yok); TimeSformer burada daha hızlı (${d.fmt(d.b.timesformer.end_to_end_ms, 0)} vs ${d.fmt(d.b.videomae.end_to_end_ms, 0)} ms). <b>Gecikme/enerji önemliyse</b> (gömülü, çok kamera): I3D, ${d.fmt(d.b.i3d.clips_per_s, 0)} klip/s ile ama ~13 puan daha düşük doğrulukla. SlowFast arada bir denge. Performans sayfasındaki Pareto grafiği bunu gösteriyor: hem daha hızlı hem daha doğru bir alternatifi olmayan modeller cephede.</p>`,
        en: (d) => `<p>It depends on the constraint. <b>If accuracy matters</b>: TimeSformer or VideoMAE (${d.top1.timesformer} / ${d.top1.videomae}, no significant difference); TimeSformer is faster here (${d.fmt(d.b.timesformer.end_to_end_ms, 0)} vs ${d.fmt(d.b.videomae.end_to_end_ms, 0)} ms). <b>If latency/energy matters</b> (embedded, many cameras): I3D at ${d.fmt(d.b.i3d.clips_per_s, 0)} clips/s, but ~13 points less accurate. SlowFast is a middle ground. The Pareto chart on the Performance page shows this: models on the front have no alternative that is both faster and more accurate.</p>`,
      } },
    // --- limits
    { cat: "limits",
      q: { tr: "Kinetics'te olmayan bir eylem gelirse ne olur?", en: "What happens with an action that is not in Kinetics?" },
      a: {
        tr: () => `<p>Model yine de 400 sınıftan birini seçer, çünkü softmax her zaman bir dağılım üretir ("kapalı küme" sınıflandırma). Bunu düşük güvenden ve yüksek entropiden kısmen anlayabiliyoruz (arayüzde %30'un altı soluk gösteriliyor), ama güvenilir bir "bilinmeyen" tespiti açık küme tanıma yöntemleri gerektirir. Pratik çözüm, ihtiyaç duyulan sınıfları içeren veriyle ince ayar. Canlı moddaki Kinetics-600 modeli bu yüzden eklendi: "el sallama" Kinetics-400'de yok.</p>`,
        en: () => `<p>The model still picks one of its 400 classes, because softmax always produces a distribution ("closed-set" classification). Low confidence and high entropy partly reveal it (the dashboard dims predictions under 30%), but reliable "unknown" detection needs open-set recognition methods. The practical fix is fine-tuning on data with the needed classes. That is why the Kinetics-600 model was added to live mode: "waving hand" is not in Kinetics-400.</p>`,
      } },
    { cat: "limits",
      q: { tr: "Modelleri kendin mi eğittin?", en: "Did you train the models yourself?" },
      a: {
        tr: () => `<p>Hayır, ve bunu açıkça belirtiyorum: tüm modeller yazarların ya da PyTorchVideo/Hugging Face'in yayınladığı Kinetics ağırlıklarıyla çalışıyor. Bu projedeki iş: dört farklı kütüphane/mimariyi tek bir arayüz ve ortak ön işleme arkasında birleştirmek, doğruluğu kendim ölçmek (1000 video), hız/bellek ölçümü, açıklanabilirlik testleri, gerçek zamanlı kayan pencere ve bu arayüz. Bir sonraki adım, son katmanı değiştirip küçük bir veri setinde ince ayar yapmak olurdu.</p>`,
        en: () => `<p>No, and I state this openly: every model runs with Kinetics weights published by the authors or by PyTorchVideo/Hugging Face. The work in this project: putting four libraries/architectures behind one interface and shared preprocessing, measuring accuracy myself (1000 videos), speed/memory benchmarks, explainability tests, the real-time sliding window, and this dashboard. A next step would be replacing the last layer and fine-tuning on a small dataset.</p>`,
      } },
    { cat: "limits", page: "live",
      q: { tr: "Gerçek zamanlı çalışabiliyor mu?", en: "Can it run in real time?" },
      a: {
        tr: (d) => `<p>Evet. Canlı modda son birkaç saniyelik kareler zaman damgalarıyla bir tamponda tutulur; arka plandaki bir iş parçacığı en yeni pencereyi sürekli modellere verir, görüntü ise ana iş parçacığında akıcı kalır. Beş model birlikte her tahmini saniyede ~3 kez, VideoMAE tek başına ~10 kez yeniliyor. Hareket değiştiğinde etiketin takip etmesi 2–3 saniye sürer, çünkü pencerenin yeni hareketle dolması gerekir. Kareler indeksle değil zamanla seçildiği için kamera hangi fps'te çalışırsa çalışsın klip doğru hızda olur.</p>`,
        en: (d) => `<p>Yes. In live mode the last few seconds of frames are kept in a buffer with timestamps; a background thread keeps feeding the newest window to the models while the picture stays smooth on the main thread. With all five models each prediction refreshes ~3 times per second, VideoMAE alone ~10 times. After a change of action the label follows in 2–3 seconds, because the window has to fill with the new action. Frames are picked by time, not by index, so the clip has the right speed whatever frame rate the camera delivers.</p>`,
      } },
    { cat: "limits", page: "live",
      q: { tr: "Canlı demodaki \"odaklı mod\" ne? Hile değil mi?", en: "What is \"focused mode\" in the live demo? Isn't it cheating?" },
      a: {
        tr: () => `<p>Odaklı modda ağ ve ağırlıklar aynı; değişen tek şey, softmax'ın 400/600 sınıfın tamamı yerine yalnızca seçilen hareketler (el sallama, alkış, içmek…) üzerinden alınması. Gerçek bir uygulamada da sistem belli bir ortamda çalışır: masa başında \"okçuluk\" ya da \"sörf\" olamayacağını bilmek bir ön bilgidir ve sınıf kümesini daraltmak yaygın bir yöntemdir. Seçilen sınıflar arasındaki sıralamayı yine tamamen model yapar.</p><p>Bunu gizlemiyorum: ekranda \"Odaklı mod\" yazıyor ve tek tıkla \"Tüm sınıflar\" moduna geçip modelin ham davranışını da gösterebilirim. Orada webcam görüntüsü Kinetics'ten farklı olduğu için (yakın çekim, oda ortamı) yakın ama yanlış sınıflara kaydığını görüyoruz: bu da sahne yanlılığının canlı bir örneği. \"El sallama\" ise yalnızca Kinetics-600 modelinde var, bu yüzden onu sadece TimeSformer K600 tanıyabilir.</p>`,
        en: () => `<p>In focused mode the network and weights are the same; the only change is that the softmax is taken over the chosen actions (waving, clapping, drinking…) instead of all 400/600 classes. A real application also runs in a known setting: knowing that \"archery\" or \"surfing\" cannot happen at a desk is prior knowledge, and restricting the label set is a common technique. The ranking among the chosen classes is still entirely the model's.</p><p>I do not hide it: the screen says \"Focused mode\", and one click switches to \"All classes\" to show the raw behaviour. There, because a webcam image differs from Kinetics (close-up, a room), the models drift to near but wrong classes: a live example of scene bias. \"Waving hand\" exists only in Kinetics-600, so only TimeSformer K600 can recognise it.</p>`,
      } },
    { cat: "limits",
      q: { tr: "Veri setinde yanlılık var mı?", en: "Is there bias in the dataset?" },
      a: {
        tr: () => `<p>Var. Kinetics YouTube'dan toplandı: belirli ortamlar, kamera açıları ve demografiler ağırlıkta, ve birçok sınıf hareketten çok sahneyle ilişkili (havuz → yüzme). Bu, modelin farklı bir ortamda (örn. kendi odamda webcam) daha kötü çalışmasına yol açabilir. Açıklanabilirlik sayfasındaki tek-kare testi ve okluzyon haritası bu bağımlılığı somut olarak gösteriyor.</p>`,
        en: () => `<p>Yes. Kinetics was collected from YouTube: certain settings, camera angles and demographics dominate, and many classes correlate with the scene more than the motion (pool → swimming). The model can work worse in a different setting (e.g. a webcam in my room). The single-frame test and occlusion map on the Explainability page show this dependence concretely.</p>`,
      } },
    // --- app
    { cat: "app", page: "system",
      q: { tr: "Bu arayüz nasıl çalışıyor?", en: "How does this dashboard work?" },
      a: {
        tr: () => `<p>Python tarafında bir FastAPI sunucusu modelleri başlangıçta bir kez GPU'ya yükler; tarayıcı küçük bir JSON API'si üzerinden analiz ister. Grafikler bağımlılıksız, elle yazılmış SVG/HTML; internet bağlantısı gerekmiyor. GPU'yu canlı mod ve diğer istekler paylaştığı için model çağrıları bir kilitle sıraya konuyor. Canlı görüntü MJPEG olarak akıyor, tahminler saniyede 4 kez sorgulanıyor. Başlatmak için: <code>python app.py</code>.</p>`,
        en: () => `<p>On the Python side a FastAPI server loads the models onto the GPU once at startup; the browser asks for analyses over a small JSON API. Charts are dependency-free hand-written SVG/HTML, so no internet is needed. The live mode and other requests share the GPU, so model calls are serialised with a lock. The live picture streams as MJPEG and predictions are polled 4 times a second. To start: <code>python app.py</code>.</p>`,
      } },
    { cat: "app", page: "performance",
      q: { tr: "CPU'da ya da fp16 ile ne olur?", en: "What about CPU or fp16?" },
      a: {
        tr: () => `<p>Performans sayfasında ölçüm modunu değiştirebilirsiniz. <b>fp16</b>: ağırlıkların yarım hassasiyetli bir kopyası çıkarılır, hız ölçülür ve tahminin fp32 ile aynı kalıp kalmadığı gösterilir. <b>CPU</b>: modeller geçici olarak işlemciye kopyalanır; GPU olmadan ne kadar yavaş olduğunu görmek için (3 çalıştırma ile sınırlı).</p>`,
        en: () => `<p>You can switch the measurement mode on the Performance page. <b>fp16</b>: a half-precision copy of the weights is made, its speed is measured, and it shows whether the prediction stays the same as fp32. <b>CPU</b>: the models are temporarily copied to the processor, to show how slow it is without a GPU (limited to 3 runs).</p>`,
      } },
    { cat: "app", page: "system",
      q: { tr: "Sonuçlar tekrar üretilebilir mi?", en: "Are the results reproducible?" },
      a: {
        tr: () => `<p>Evet. Kod GitHub'da (testler GitHub Actions'ta her push'ta çalışıyor), ağırlıklar ilk çalıştırmada otomatik iniyor, değerlendirme alt kümesi bir betikle indiriliyor (<code>tools/k400_val_subset.py</code>) ve <code>evaluate.py</code> aynı sayıları üretiyor. Çıkarım deterministik; GPU'da cuDNN'den gelen çok küçük sayısal farklar olabilir ama tahminleri değiştirmez. Komutlar Sistem sayfasında.</p>`,
        en: () => `<p>Yes. The code is on GitHub (tests run on GitHub Actions on every push), weights download automatically on first run, the evaluation subset is fetched with a script (<code>tools/k400_val_subset.py</code>) and <code>evaluate.py</code> reproduces the numbers. Inference is deterministic; cuDNN can cause tiny numerical differences on the GPU that do not change the predictions. The commands are on the System page.</p>`,
      } },
  ],
};
