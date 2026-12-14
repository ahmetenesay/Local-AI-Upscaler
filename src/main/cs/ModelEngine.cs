using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace LocalAIUpscaler;

/// <summary>
/// Model listesinde ve katalogda gösterilen zengin model kaydı.
/// </summary>
public sealed record ModelItem(
    string DisplayName,
    string FullPath,
    string ModelType = "Upscale",
    string Category = "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya",
    string Scale = "4x",
    string Description = "",
    string Architecture = "",
    string TierBadge = "⚖️ Dengeli")
{
    public override string ToString() => DisplayName;
}

/// <summary>
/// src/main/models-onnx içindeki tüm ONNX modellerini ayırt eden, anlaşılır isimler,
/// mimari etiketleri ve kategorilerle sınıflandıran akıllı katalog.
/// </summary>
public static class ModelCatalog
{
    public static readonly string[] Categories = new[]
    {
        "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya",
        "🎨 Dijital Sanat, Çizim & Anime",
        "💻 Teknik Uygulama, IDE & Arayüz (Kod/Metin)",
        "🧱 Blok / Piksel Oyunları (Minecraft vb.) & Retro",
        "🎮 3D Oyunlar, Render & CGI Videoları",
        "🧹 Restorasyon, Gürültü & JPEG Temizleme",
        "🎬 Frame Interpolation (Akıcı FPS)",
        "🎵 Bant Genişliği & 48 kHz Frekans Sentezi",
        "🎙️ Ses Restorasyonu & Yeniden Sentez",
        "🔇 Yüksek Çözünürlüklü Gürültü & Yankı Temizleme",
        "📂 Özel / Harici Modeller (.onnx)"
    };

    private static readonly HashSet<string> CompanionOnlyAudioFiles = new(StringComparer.OrdinalIgnoreCase)
    {
        "vocoder.onnx",
        "decoder_1.onnx",
        "decoder_2.onnx",
        "spec_head.onnx",
        "bigvgan.onnx",
        "feature_extractor.onnx"
    };

    public static bool IsHiddenCompanionModel(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return false;
        return CompanionOnlyAudioFiles.Contains(Path.GetFileName(filePath));
    }

    public static bool IsAudioModel(ModelItem? item) =>
        item != null && item.ModelType.StartsWith("Audio", StringComparison.OrdinalIgnoreCase);

    public static bool IsAudioModelFile(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath)) return false;
        if (IsHiddenCompanionModel(filePath)) return true;
        var item = Classify(filePath, filePath);
        return IsAudioModel(item);
    }

    public static ModelItem Classify(string filename, string fullPath)
    {
        string exactName = Path.GetFileName(filename).ToLowerInvariant();
        string fn = Path.GetFileNameWithoutExtension(filename);
        string lower = fn.ToLowerInvariant();

        // 0. SES MODELLERİ (Görsel/Video motorundan tamamen ayrık)
        if (lower.Contains("ap_bwe_8k"))
            return new ModelItem("AP-BWE 8k→48k • Kayıplı Frekans Sentezi", fullPath, "Audio Synthesis", "🎵 Bant Genişliği & 48 kHz Frekans Sentezi", "48 kHz",
                "MP3/OGG gibi 8 kHz üstü kesilmiş seslerin 24 kHz Nyquist'e kadar tüm harmoniklerini yeniden sentezler.", "AP-BWE", "🎵 48 kHz Sentez");
        if (lower.Contains("ap_bwe_12k"))
            return new ModelItem("AP-BWE 12k→48k • Geniş Bant 48 kHz", fullPath, "Audio Synthesis", "🎵 Bant Genişliği & 48 kHz Frekans Sentezi", "48 kHz",
                "12–16 kHz'den kesilmiş ses dosyalarına kristal parlaklığında 48 kHz üst frekanslar ekler.", "AP-BWE", "💎 Stüdyo 48k");
        if (lower.Contains("mossformer2_sr"))
            return new ModelItem("MossFormer2 SR 48 kHz • Süper Çözünürlük", fullPath, "Audio Synthesis", "🎵 Bant Genişliği & 48 kHz Frekans Sentezi", "48 kHz",
                "Mel-spektrogram dönüşümüyle düşük örnekleme/kaliteli sesleri yüksek netlikte 48 kHz'e yükseltir.", "MossFormer2", "👑 48 kHz SR");
        if (exactName == "analysis.onnx")
            return new ModelItem("VoiceFixer 48 kHz • Tam Ses Restorasyonu (Pipeline)", fullPath, "Audio Restoration", "🎙️ Ses Restorasyonu & Yeniden Sentez", "48 kHz",
                "Analysis + Vocoder ikili boru hattı ile kayıplı, boğuk ve gürültülü kayıtları 48 kHz olarak sıfırdan sentezler.", "VoiceFixer", "💎 Çift Aşama");
        if (exactName == "feature_extractor.int8_1.onnx")
            return new ModelItem("Neural Audio Restorer Pro • Derin Sentez (HQ)", fullPath, "Audio Restoration", "🎙️ Ses Restorasyonu & Yeniden Sentez", "48 kHz",
                "Yüksek kapasiteli INT8 öznitelik çıkarıcı + Decoder-1 nöral vokoder boru hattı.", "FeatureExt+Dec1", "👑 Ultra HQ");
        if (exactName == "feature_extractor.int8_2.onnx")
            return new ModelItem("Neural Audio Restorer Fast • Dengeli Sentez", fullPath, "Audio Restoration", "🎙️ Ses Restorasyonu & Yeniden Sentez", "48 kHz",
                "Hızlı INT8 öznitelik çıkarıcı + Decoder-2 kod çözücü boru hattı.", "FeatureExt+Dec2", "⚡ Hızlı HQ");
        if (exactName == "flowfield.onnx")
            return new ModelItem("FlowField + BigVGAN • Nöral Frekans Sentezi", fullPath, "Audio Synthesis", "🎵 Bant Genişliği & 48 kHz Frekans Sentezi", "48 kHz",
                "Akış alanı (Flow-Matching) + BigVGAN vokoder boru hattıyla kayıp harmonikleri yeniden üretir.", "FlowField+BigVGAN", "🧬 Flow Sentez");
        if (exactName == "backbone.onnx")
            return new ModelItem("Backbone + SpecHead • Kompleks Spektrum Sentezi", fullPath, "Audio Synthesis", "🎵 Bant Genişliği & 48 kHz Frekans Sentezi", "48 kHz",
                "Mel özniteliklerinden Real+Imag kompleks faz/genlik üreterek iSTFT ile 48 kHz ses oluşturur.", "Backbone+Spec", "⚖️ Dengeli");
        if (exactName == "model.onnx")
            return new ModelItem("Waveform Audio SR • Doğrudan Dalga Restorasyonu", fullPath, "Audio Restoration", "🎙️ Ses Restorasyonu & Yeniden Sentez", "48 kHz",
                "Ham dalga formu üzerinde çalışan ultra hafif uçtan uca ses yenileme ve restorasyon ağı.", "WaveSR", "⚡ Hafif");
        if (lower.StartsWith("hush-v"))
        {
            string ver = exactName.Replace("hush-", "").Replace(".onnx", "").ToUpperInvariant();
            return new ModelItem($"Hush {ver} • Kompleks STFT Restorasyon", fullPath, "Audio Restoration", "🔇 Yüksek Çözünürlüklü Gürültü & Yankı Temizleme", "48 kHz",
                $"Kompleks STFT spektrumunda arka plan kirini temizleyip temiz harmonikleri korur ({ver}).", $"Hush {ver}", ver == "V3" ? "💎 En Yeni" : "🧹 Spektral");
        }
        if (lower.Contains("dpdfnet8_48khz"))
            return new ModelItem("DPDFNet-8 48 kHz HR • Durumlu Tam Bant", fullPath, "Audio Restoration", "🔇 Yüksek Çözünürlüklü Gürültü & Yankı Temizleme", "48 kHz",
                "48 kHz tam bant (960-pt pencere) iç durumlu nöral yüksek çözünürlüklü ses iyileştirme ağı.", "DPDFNet-8 HR", "💎 48k HR");
        if (lower.Contains("dpdfnet2_48khz"))
            return new ModelItem("DPDFNet-2 48 kHz HR • Hızlı Tam Bant", fullPath, "Audio Restoration", "🔇 Yüksek Çözünürlüklü Gürültü & Yankı Temizleme", "48 kHz",
                "Ultra hızlı durumlu yüksek çözünürlüklü 48 kHz ses temizleme ve netleştirme.", "DPDFNet-2 HR", "⚡ Hızlı 48k");
        if (lower.Contains("dpdfnet8"))
            return new ModelItem("DPDFNet-8 Standart • Çift Yol Netleştirme", fullPath, "Audio Restoration", "🔇 Yüksek Çözünürlüklü Gürültü & Yankı Temizleme", "48 kHz",
                "Çift yollu durumlu spektral filtreleme ağı.", "DPDFNet-8", "⚖️ Dengeli");
        if (lower.Contains("denoiser_core"))
            return new ModelItem("Denoiser Core • Kompakt Kompleks STFT", fullPath, "Audio Restoration", "🔇 Yüksek Çözünürlüklü Gürültü & Yankı Temizleme", "48 kHz",
                "Hafif kompleks genlik/faz temizleme çekirdeği.", "DenoiserCore", "⚡ Ultra Hızlı");
        if (IsHiddenCompanionModel(filename))
            return new ModelItem($"{fn} (Boru Hattı Alt Modülü)", fullPath, "Audio Companion", "🎙️ Ses Restorasyonu & Yeniden Sentez", "48 kHz",
                "Üst seviye ses boru hattının yardımcı aşama dosyası.", "Audio Stage", "🔧 Alt Modül");

        // 1. Frame Interpolation (RIFE - 4 model)
        if (lower.Contains("rife"))
        {
            if (lower.Contains("heavy"))
                return new ModelItem("RIFE v4.26 Heavy • Sinematik Optik Akış", fullPath, "Frame Interpolate", "🎬 Frame Interpolation (Akıcı FPS)", "2x FPS",
                    "Karmaşık ve hızlı hareketli sahneler için en yüksek hassasiyetli derin optik akış.", "RIFE v4.26 Heavy", "💎 Ultra");
            if (lower.Contains("ensemble"))
                return new ModelItem("RIFE v4.9 Ensemble • Çift Geçişli Akıcı", fullPath, "Frame Interpolate", "🎬 Frame Interpolation (Akıcı FPS)", "2x FPS",
                    "Çok ölçekli çift hareket tahmini ile titremesiz ipeksi akıcılık.", "RIFE v4.9 Ensemble", "💎 Kalite");
            if (lower.Contains("v426") || lower.Contains("4.26"))
                return new ModelItem("RIFE v4.26 Standart • Hızlı Kare Katlayıcı", fullPath, "Frame Interpolate", "🎬 Frame Interpolation (Akıcı FPS)", "2x FPS",
                    "En güncel RIFE v4.26 mimarisi ile videoyu 2 kat FPS değerine taşır.", "RIFE v4.26", "⚡ Hızlı");
            return new ModelItem("RIFE v4.9 Klasik • Dengeli Kare Üretimi", fullPath, "Frame Interpolate", "🎬 Frame Interpolation (Akıcı FPS)", "2x FPS",
                "Düşük VRAM kullanımıyla günlük videoları akıcı 60+ FPS yapar.", "RIFE v4.9", "⚖️ Dengeli");
        }

        // 2. Teknik Uygulama, IDE, Arayüz, Metin & Ekran Kaydı
        if (lower.Contains("lightweightsr") && lower.Contains("_x2"))
            return new ModelItem("SwinIR-S Net Ekran • IDE, Kod & Terminal", fullPath, "Upscale", "💻 Teknik Uygulama, IDE & Arayüz (Kod/Metin)", "2x",
                "Kod editörleri, terminal yazıları ve keskin pencere arayüzleri için sıfır bulanıklık.", "SwinIR-S DIV2K", "⚡ Çok Hızlı");
        if (lower.Contains("lightweightsr") && lower.Contains("_x3"))
            return new ModelItem("SwinIR-S Metin Odaklı • PDF & Screencast", fullPath, "Upscale", "💻 Teknik Uygulama, IDE & Arayüz (Kod/Metin)", "3x",
                "Okunaklı küçük fontlar, teknik eğitim videoları ve sunum kayıtları için ideal.", "SwinIR-S DIV2K", "⚡ Hızlı");
        if (lower.Contains("classicalsr") && lower.Contains("_x2"))
            return new ModelItem("SwinIR-M Keskin UI • Masaüstü & Grafik", fullPath, "Upscale", "💻 Teknik Uygulama, IDE & Arayüz (Kod/Metin)", "2x",
                "Vektör arayüz elemanlarını ve ince çizgileri bozmadan 2 kat netleştirir.", "SwinIR-M DF2K", "⚖️ Dengeli");

        // 3. Minecraft, Blok, Voxel & Retro Oyunlar
        if ((lower.Contains("classicalsr") && lower.Contains("_x3")) || lower.Contains("minecraft") || lower.Contains("voxel") || lower.Contains("pixel"))
            return new ModelItem("SwinIR-M Blok & Piksel Koruma • Minecraft/Retro", fullPath, "Upscale", "🧱 Blok / Piksel Oyunları (Minecraft vb.) & Retro", "3x",
                "Blok dokularını ve piksel sınırlarını yapay yumuşatma olmadan netleştirir.", "SwinIR-M DF2K", "🧱 Piksel");

        // 4. 3D Oyunlar, Render & CGI Videoları
        if (lower.Contains("gameupv2") || lower.Contains("gameup"))
        {
            bool isSmall = lower.Contains("small");
            return new ModelItem(
                isSmall ? "GameUp V2 Small • Hızlı 3D Oyun Doku" : "GameUp V2 • Yüksek Kalite 3D Oyun Doku",
                fullPath,
                "Upscale",
                "🎮 3D Oyunlar, Render & CGI Videoları",
                "2x",
                isSmall
                    ? "3D oyun dokuları ve CGI render sahneleri için hızlı ve hafif TSCUNet mimarisi."
                    : "Unreal/Unity dokuları ve CGI oyun renderları için yüksek kaliteli TSCUNet ağ modeli.",
                isSmall ? "TSCUNet Small" : "TSCUNet",
                isSmall ? "⚡ Hızlı Doku" : "🎮 3D Doku");
        }
        if (lower.Contains("ultrasharp"))
            return new ModelItem("UltraSharp FP32 • 3D Oyun & CGI Sinematik", fullPath, "Upscale", "🎮 3D Oyunlar, Render & CGI Videoları", "4x",
                "3D oyun grafikleri, dokular, Unreal/Blender render ve ara sahneler için yüksek keskinlik.", "ESRGAN FP32", "💎 Ultra Net");

        // 5. Digital Art, Illustration & Anime
        if (lower.Contains("safa"))
        {
            if (lower.Contains("adaptive1x"))
                return new ModelItem("SAFA v0.5 Adaptive 1x • Çizgi Netleştirici", fullPath, "Upscale", "🎨 Dijital Sanat, Çizim & Anime", "1x",
                    "Boyutu değiştirmeden anime hatlarını ve sıkıştırma lekelerini onarır.", "SAFA v0.5", "✏️ Çizgi");
            if (lower.Contains("non_adaptive"))
                return new ModelItem("SAFA v0.5 Cel-Shade • Düz Anime & Çizgi Film", fullPath, "Upscale", "🎨 Dijital Sanat, Çizim & Anime", "2x",
                    "Düz renk alanlarını temiz tutup mürekkep çizgilerini belirginleştirir.", "SAFA v0.5", "🎨 Anime");
            return new ModelItem("SAFA v0.5 Adaptive • Detaylı Anime & Manga", fullPath, "Upscale", "🎨 Dijital Sanat, Çizim & Anime", "2x",
                "Karmaşık gölgelendirmeli illüstrasyon ve animeler için akıllı hat koruma.", "SAFA v0.5", "💎 Kalite");
        }
        if (lower.Contains("classicalsr") && lower.Contains("_x8"))
            return new ModelItem("SwinIR Classical Ultra • Aşırı Yakınlaştırma", fullPath, "Upscale", "🎨 Dijital Sanat, Çizim & Anime", "8x",
                "Çok küçük görselleri ve ikonları tek geçişte 8 kat büyüten üst düzey transformatör.", "SwinIR-M DF2K", "🔎 8x Dev");
        if (lower.Contains("classicalsr") && lower.Contains("_x4"))
            return new ModelItem("SwinIR Classical DF2K • Yüksek Kalite Çizim", fullPath, "Upscale", "🎨 Dijital Sanat, Çizim & Anime", "4x",
                "Dijital illüstrasyon, konsept sanatı ve vektör çalışmaları için pürüzsüz büyütme.", "SwinIR-M DF2K", "💎 Kalite");
        if (lower.Contains("lightweightsr") && lower.Contains("_x4"))
            return new ModelItem("SwinIR-S Hafif DIV2K • Hızlı Sanat & Vektör", fullPath, "Upscale", "🎨 Dijital Sanat, Çizim & Anime", "4x",
                "Düşük donanımlarda bile saniyeler içinde temiz 4x dijital görsel üretir.", "SwinIR-S DIV2K", "⚡ Hızlı");

        // 6. Restoration, Denoise & JPEG Artifact Removal
        if (lower.Contains("scunet"))
        {
            if (lower.Contains("real_gan"))
                return new ModelItem("SCUNet Real GAN • Gerçekçi Doku Restorasyonu", fullPath, "Upscale", "🧹 Restorasyon, Gürültü & JPEG Temizleme", "1x",
                    "Eski veya bozuk fotoğraflardaki gürültüyü temizlerken doğal mikro doku üretir.", "SCUNet GAN", "💎 Restorasyon");
            if (lower.Contains("real_psnr"))
                return new ModelItem("SCUNet Real PSNR • Saf Doğal Denoise", fullPath, "Upscale", "🧹 Restorasyon, Gürültü & JPEG Temizleme", "1x",
                    "Sahte detay eklemeden yüksek doğrulukla kamera gürültüsünü temizler.", "SCUNet PSNR", "⚖️ Doğal");
            string level = lower.Contains("_15") ? "Seviye 15 (Hafif)" : lower.Contains("_25") ? "Seviye 25 (Orta)" : "Seviye 50 (Ağır)";
            bool isGray = lower.Contains("gray");
            string modeLabel = isGray ? "Monokrom" : "Renkli";
            string shortLevel = lower.Contains("_15") ? "15" : lower.Contains("_25") ? "25" : "50";
            return new ModelItem($"SCUNet {modeLabel} (S{shortLevel}) • {level} Gren", fullPath, "Upscale", "🧹 Restorasyon, Gürültü & JPEG Temizleme", "1x",
                $"{(isGray ? "Siyah-beyaz" : "Renkli")} görüntülerde {level.ToLowerInvariant()} ISO grenini yok eder.", $"SCUNet {modeLabel}", "🧹 Denoise");
        }
        if (lower.Contains("graydn") || lower.Contains("colordn"))
        {
            bool isGray = lower.Contains("graydn");
            string shortN = lower.Contains("noise15") ? "N15" : lower.Contains("noise25") ? "N25" : "N50";
            string strength = lower.Contains("noise15") ? "Hafif Gürültü" : lower.Contains("noise25") ? "Orta Gürültü" : "Ağır Gürültü";
            return new ModelItem($"SwinIR {(isGray ? "Gri" : "Renkli")} Denoise ({shortN}) • {strength}", fullPath, "Upscale", "🧹 Restorasyon, Gürültü & JPEG Temizleme", "1x",
                $"SwinIR-M gürültü giderme ağı ile {(isGray ? "siyah-beyaz" : "renkli")} {strength.ToLowerInvariant()} temizliği.", "SwinIR-M DFWB", "🧹 Denoise");
        }
        if (lower.Contains("car_"))
        {
            bool isColor = lower.Contains("colorcar");
            string q = lower.Contains("jpeg10") ? "Q10" : lower.Contains("jpeg20") ? "Q20" : lower.Contains("jpeg30") ? "Q30" : "Q40";
            string severity = lower.Contains("jpeg10") ? "Çok Ağır Blok Onarımı" : lower.Contains("jpeg20") ? "Yüksek Onarım" : lower.Contains("jpeg30") ? "Orta Onarım" : "Hafif Onarım";
            return new ModelItem($"SwinIR {(isColor ? "Renkli" : "Gri")} JPEG İzi ({q}) • {severity}", fullPath, "Upscale", "🧹 Restorasyon, Gürültü & JPEG Temizleme", "1x",
                $"Düşük kaliteli JPEG ({q}) sıkıştırma karelerini ve artefaktları temizler.", "SwinIR-M CAR", "🔧 JPEG Onarım");
        }

        // 7. Nature, Photography & Real-World
        if (lower.Contains("nomos2_otf") || lower.Contains("otf"))
            return new ModelItem("Nomos2 OTF • Gerçek Zamanlı Fotoğraf & Sanat", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "On-The-Fly genel fotoğraf ve sanat görselleri için optimize edilmiş çok yönlü ESRGAN mimarisi.", "ESRGAN FP32", "⚡ Hızlı Foto");

        if (lower.Contains("nomoswebphoto"))
            return new ModelItem("Nomos WebPhoto • Web & Sosyal Medya Fotoğraf", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "İnternetten ve sosyal medyadan indirilen sıkıştırılmış fotoğrafları temizleyip 4 kat büyütür.", "ESRGAN FP32", "🌐 Web Foto");

        if (lower.Contains("realwebphoto"))
            return new ModelItem("RealWebPhoto v4 DAT2 • Bozuk Web Fotoğraf Onarım", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "İleri düzey DAT2 mimarisi ile ağır bozulmuş web fotoğraflarını netleştirir ve onarır.", "DAT2", "💎 Yüksek Kalite");

        if (lower.Contains("nomos2_hq_mosr") || lower.Contains("mosr"))
            return new ModelItem("Nomos2 HQ MOSR • Ultra Kompakt Detay", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "Kompakt MOSR mimarisi ile az bellek tüketerek ultra yüksek keskinlikte fotoğraf üretir.", "MOSR", "💎 Kompakt HQ");

        if (lower.Contains("nomos8kschat") || lower.Contains("schat"))
            return new ModelItem("Nomos8k SCHAT-L • Başyapıt Fotoğraf & Portre", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "Cilt, saç, kumaş ve doğa dokularında en üst seviye hibrit dikkat transformatörü.", "HAT-Large", "👑 En Yüksek Kalite");
        if (lower.Contains("nomos8kdat") || lower.Contains("dat"))
            return new ModelItem("Nomos8k DAT • Ultra Mikro Doku & Manzara", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "Çift eksenli dikkat mimarisiyle gerçek dünya fotoğraflarında olağanüstü keskinlik.", "DAT", "💎 Ultra Detay");
        if (lower.Contains("liveaction") || lower.Contains("span"))
            return new ModelItem("LiveAction SPAN • Gerçek Kamera & Film/Dizi", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "2x",
                "Gerçek çekim videolar, filmler ve yüksek hızlı kare işleme için optimize edilmiş ağ.", "SPAN", "⚡ Video Hızı");
        if (lower.Contains("realsr"))
        {
            if (lower.Contains("swinir-l") && lower.Contains("_gan"))
                return new ModelItem("SwinIR-L RealSR GAN • Büyük Ağ Doku Üretimi", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                    "Büyük kapasiteli model; eski ve bulanık fotoğraflara gerçekçi doku kazandırır.", "SwinIR-L GAN", "💎 Büyük Ağ");
            if (lower.Contains("swinir-l") && lower.Contains("_psnr"))
                return new ModelItem("SwinIR-L RealSR PSNR • Büyük Ağ Saf Kalite", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                    "Yapay doku uydurmadan orijinal fotoğrafa sadık kalarak en temiz 4x büyütme.", "SwinIR-L PSNR", "💎 Aslına Sadık");
            string sc = lower.Contains("_x2") ? "2x" : "4x";
            bool isGan = lower.Contains("_gan");
            if (lower.Contains("swinir-m"))
                return new ModelItem($"SwinIR-M RealSR {(isGan ? "GAN" : "PSNR")} • {(isGan ? "Gerçekçi Doku" : "Doğal Dengeli")} ({sc})", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", sc,
                    isGan ? $"Bozulmuş gerçek fotoğraflarda dengeli {sc} keskinleştirme ve doku onarımı." : $"Gürültüsüz, pürüzsüz ve orijinaline sadık {sc} büyütme.", $"SwinIR-M {(isGan ? "GAN" : "PSNR")}", "⚖️ Dengeli");
            return new ModelItem("SwinIR RealSR Standart • Genel Fotoğraf", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "4x",
                "Her türlü gerçek dünya fotoğrafında güvenilir standart 4x büyütme.", "SwinIR RealSR", "⚖️ Standart");
        }
        if (lower.Contains("rt_ldr"))
        {
            bool isSmall = lower.Contains("small");
            return new ModelItem(isSmall ? "RT-LDR Hızlı • Anlık Işık & Tonlama" : "RT-LDR Tam • Canlı Dinamik Aydınlatma", fullPath, "Upscale", "🌿 Doğal Yaşam, Fotoğraf & Gerçek Dünya", "1x",
                isSmall ? "Karanlık karelerde ultra hafif gerçek zamanlı dinamik aralık ve ton iyileştirme." : "Karanlık ve düşük kontrastlı fotoğraflara derin aydınlık ve zengin HDR ton katar.",
                isSmall ? "RT-LDR Small" : "RT-LDR", isSmall ? "⚡ Anlık" : "☀️ HDR Ton");
        }

        // Fallback (Custom / External models)
        return new ModelItem(fn, fullPath, "Upscale", "📂 Özel / Harici Modeller (.onnx)", "Custom",
            "Kullanıcı tarafından dışarıdan eklenen özel ONNX yapay zeka ağı.", "ONNX Custom", "📂 Özel");
    }
}

public enum ModelTaskKind
{
    Upscale,
    Restore,
    FrameInterpolation,
    AudioSynthesis,
    AudioRestoration
}

/// <summary>
/// Input/output tensor contract and pre/post-processing rules for a single ONNX model.
/// </summary>
public sealed record ModelTensorSpec
{
    public string ModelName { get; init; } = string.Empty;
    public ModelTaskKind TaskKind { get; init; } = ModelTaskKind.Upscale;
    public int ScaleFactor { get; init; } = 4;
    public int TileAlign { get; init; } = 32;

    public string InputName { get; init; } = "input";
    public string? SecondInputName { get; init; }
    public string? TimestepInputName { get; init; }
    public string OutputName { get; init; } = "output";

    public int InputChannels { get; init; } = 3;
    public int OutputChannels { get; init; } = 3;
    public int? FixedWidth { get; init; }
    public int? FixedHeight { get; init; }
    public bool UseFloat16 { get; init; } = false;
    public bool NormalizeSigned { get; init; } = false; // false: [0,1], true: [-1,1]
    public bool SwapRB { get; init; } = false;          // false: RGB, true: BGR
    public bool ChannelLast { get; init; } = false;     // false: NCHW, true: NHWC
}

/// <summary>
/// Central model engine that defines input/output tensors individually for all ONNX models
/// and manages tensor preparation/decoding operations.
/// </summary>
public static class ModelEngine
{
    /// <summary>
    /// Computes the safe optimal (TileSize, TilePad) pair based on the hardware's current dedicated VRAM budget
    /// (without System RAM overflow), model architecture memory complexity (Attention O(N^2) vs CNN), and Image/Video mode.
    /// (computed per model/hardware).
    /// </summary>
    public static (int TileSize, int TilePad) GetOptimalTileConfig(
        DeviceEnumerator.DeviceInfo? device,
        ModelTensorSpec spec,
        bool isVideo = false,
        bool tileProcessingEnabled = true,
        long? availableDedicatedVramMb = null)
    {
        if (spec.FixedWidth.HasValue && spec.FixedHeight.HasValue)
            return (spec.FixedWidth.Value, 0);

        string lower = spec.ModelName.ToLowerInvariant();
        bool isUltraHeavy = lower.Contains("schat") || lower.Contains("swinir-l") || lower.Contains("hat");
        bool isHeavy = !isUltraHeavy && (lower.Contains("dat") || lower.Contains("swinir-m") || lower.Contains("scunet") || lower.Contains("classicalsr"));

        long vramMb = device?.DedicatedVideoMemoryMb ?? 0;
        long sharedMb = device?.SharedSystemMemoryMb ?? 0;
        var devType = device?.DeviceType ?? DeviceEnumerator.DeviceType.Unknown;

        int rawTile;
        int pad = 24;

        if (devType == DeviceEnumerator.DeviceType.dGPU)
        {
            // STRICT RULE: Shared system RAM (SharedSystemMemoryMb) is never counted on dGPU.
            // Since DXGI Budget already subtracts driver-reserved space, a 256 MB live safety margin is sufficient;
            // FP16 models use ~2x less intermediate tensor memory, allowing a higher tile ceiling.
            long usableVramMb = availableDedicatedVramMb.HasValue
                ? Math.Max(0, availableDedicatedVramMb.Value - 256)
                : Math.Max(0, vramMb - 1024);

            bool fp16 = spec.UseFloat16;
            int minTensor = isUltraHeavy ? 128 : isHeavy ? 160 : 192;
            int maxTensor = isUltraHeavy
                ? (fp16 ? 432 : 352)
                : isHeavy
                    ? (fp16 ? 576 : 512)
                    : (fp16 ? 896 : 704);

            double ratio = Math.Clamp((usableVramMb - 1500.0) / 9000.0, 0.0, 1.0);
            int targetTensor = (int)Math.Round(minTensor + (maxTensor - minTensor) * ratio);

            pad = usableVramMb >= 5000 ? 24 : (usableVramMb >= 2500 ? 16 : 12);
            rawTile = Math.Max(minTensor - 2 * pad, targetTensor - 2 * pad);
        }
        else if (devType == DeviceEnumerator.DeviceType.iGPU)
        {
            // Modern iGPU with high shared memory (e.g. Core Ultra / Radeon 780M)
            if (sharedMb >= 12_000)
                rawTile = isUltraHeavy ? 192 : isHeavy ? 256 : (isVideo ? 384 : 320);
            else
                rawTile = isUltraHeavy ? 160 : isHeavy ? 192 : 256;
            pad = 16;
        }
        else if (devType == DeviceEnumerator.DeviceType.NPU)
        {
            // NPU SRAM/speed optimization
            rawTile = isUltraHeavy ? 160 : isHeavy ? 192 : 256;
            pad = 16;
        }
        else
        {
            // CPU fallback
            rawTile = 192;
            pad = 16;
        }

        int align = Math.Max(1, spec.TileAlign);
        int alignedTile = Math.Max(align, (rawTile / align) * align);
        return (alignedTile, pad);
    }

    /// <summary>
    /// Generates a complete input/output tensor profile based on the model filename and actual tensor metadata in the open ONNX session.
    /// (from the open ONNX session).
    /// </summary>
    public static ModelTensorSpec ResolveSpec(string modelPath, InferenceSession? session = null)
    {
        string fn = Path.GetFileNameWithoutExtension(modelPath);
        string lower = fn.ToLowerInvariant();

        // 1. Base architectural parameters by model family (scale, alignment, channels)
        var spec = ResolveByModelName(fn, lower);

        // 2. If a live ONNX session exists, verify actual tensor names, data type (FP16/FP32), and channel count
        if (session != null && session.InputMetadata.Count > 0 && session.OutputMetadata.Count > 0)
        {
            var inputKeys = session.InputMetadata.Keys.ToList();
            var primaryInMeta = session.InputMetadata[inputKeys[0]];
            var outputEntry = session.OutputMetadata.First();

            bool isFp16 = primaryInMeta.ElementDataType == TensorElementType.Float16;
            int[] inDims = primaryInMeta.Dimensions;
            int[] outDims = outputEntry.Value.Dimensions;

            // NCHW vs NHWC detection
            bool nhwc = inDims.Length == 4 && inDims[3] is 1 or 3 or 6 && inDims[1] is not (1 or 3 or 6);
            int inChannels = spec.InputChannels;
            if (inDims.Length == 4)
            {
                int dimC = nhwc ? inDims[3] : inDims[1];
                if (dimC > 0) inChannels = dimC;
            }

            int outChannels = spec.OutputChannels;
            if (outDims.Length == 4)
            {
                int dimC = nhwc ? outDims[3] : outDims[1];
                if (dimC > 0) outChannels = dimC;
            }

            int? fixedW = spec.FixedWidth;
            int? fixedH = spec.FixedHeight;
            if (inDims.Length == 4)
            {
                int dimH = nhwc ? inDims[1] : inDims[2];
                int dimW = nhwc ? inDims[2] : inDims[3];
                if (dimH > 0 && dimW > 0)
                {
                    fixedH = dimH;
                    fixedW = dimW;
                }
            }

            // Second input tensor (e.g. RIFE two frames or timestep)
            string? secondIn = inputKeys.Count > 1 ? inputKeys[1] : null;
            string? timestepIn = inputKeys.FirstOrDefault(k =>
                k.Contains("time", StringComparison.OrdinalIgnoreCase) ||
                k.Equals("t", StringComparison.OrdinalIgnoreCase));

            if (secondIn != null && string.Equals(secondIn, timestepIn, StringComparison.OrdinalIgnoreCase))
                secondIn = inputKeys.FirstOrDefault(k => k != inputKeys[0] && k != timestepIn);

            spec = spec with
            {
                InputName = inputKeys[0],
                SecondInputName = secondIn,
                TimestepInputName = timestepIn,
                OutputName = outputEntry.Key,
                InputChannels = inChannels,
                OutputChannels = outChannels,
                FixedWidth = fixedW,
                FixedHeight = fixedH,
                UseFloat16 = isFp16,
                ChannelLast = nhwc
            };
        }

        AppLogger.Info(
            "ModenEngine [{0}]: Giriş='{1}' ({2}ch, {3}, Align={4}), Çıkış='{5}' ({6}ch, {7}x)",
            spec.ModelName,
            spec.InputName,
            spec.InputChannels,
            spec.UseFloat16 ? "FP16" : "FP32",
            spec.TileAlign,
            spec.OutputName,
            spec.OutputChannels,
            spec.ScaleFactor);

        return spec;
    }

    private static ModelTensorSpec ResolveByModelName(string fn, string lower)
    {
        // Audio models (executed by AudioProcessor via dedicated pipeline)
        var classified = ModelCatalog.Classify(fn + ".onnx", fn + ".onnx");
        if (ModelCatalog.IsAudioModel(classified))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = classified.ModelType.Contains("Synthesis", StringComparison.OrdinalIgnoreCase)
                    ? ModelTaskKind.AudioSynthesis
                    : ModelTaskKind.AudioRestoration,
                ScaleFactor = 1,
                TileAlign = 1,
                InputChannels = 1,
                OutputChannels = 1
            };
        }

        // RIFE Frame Interpolation models
        if (lower.Contains("rife"))
        {
            if (lower.Contains("v426_x2") || lower.Contains("v4.26_x2"))
            {
                return new ModelTensorSpec
                {
                    ModelName = fn,
                    TaskKind = ModelTaskKind.FrameInterpolation,
                    ScaleFactor = 1,
                    TileAlign = 32,
                    InputName = "img0",
                    SecondInputName = "img1",
                    OutputName = "middle",
                    InputChannels = 3,
                    OutputChannels = 3
                };
            }
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.FrameInterpolation,
                ScaleFactor = 1,
                TileAlign = 32,
                InputName = "input",
                OutputName = "output",
                InputChannels = 7, // [I0(3), I1(3), timestep(1)]
                OutputChannels = 3
            };
        }

        // SwinIR Grayscale Denoise (004_grayDN) & Grayscale CAR (006_CAR)
        if (lower.Contains("graydn") || (lower.Contains("006_car_") && !lower.Contains("colorcar")))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Restore,
                ScaleFactor = 1,
                TileAlign = lower.Contains("w7") ? 7 : 8,
                InputChannels = 1,
                OutputChannels = 1
            };
        }

        // SwinIR Color Denoise (005_colorDN) & Color CAR (006_colorCAR)
        if (lower.Contains("colordn") || lower.Contains("colorcar"))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Restore,
                ScaleFactor = 1,
                TileAlign = lower.Contains("w7") ? 7 : 8,
                InputChannels = 3,
                OutputChannels = 3
            };
        }

        // SwinIR Super-Resolution series (001_classicalSR, 002_lightweightSR, 003_realSR, swinir_realsr_x4)
        if (lower.Contains("swinir_realsr"))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = 4,
                TileAlign = 64,
                InputName = "image",
                OutputName = "upscaled",
                InputChannels = 3,
                OutputChannels = 3,
                FixedWidth = 64,
                FixedHeight = 64
            };
        }
        if (lower.Contains("swinir") || lower.Contains("classicalsr") || lower.Contains("lightweightsr") || lower.Contains("realsr"))
        {
            int scale = lower.Contains("_x8") ? 8 : lower.Contains("_x3") ? 3 : lower.Contains("_x2") ? 2 : 4;
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = scale,
                TileAlign = lower.Contains("w7") ? 7 : 8,
                InputChannels = 3,
                OutputChannels = 3
            };
        }

        // GameUp V2 (TSCUNet — 15-channel 5-frame temporal input; checked before "scunet" because it contains "tscunet")
        if (lower.Contains("gameup"))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = 2,
                TileAlign = 32,
                InputChannels = 15,
                OutputChannels = 3
            };
        }

        // SCUNet (Color / Gray / Real GAN / Real PSNR)
        if (lower.Contains("scunet"))
        {
            bool isGray = lower.Contains("gray");
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Restore,
                ScaleFactor = 1,
                TileAlign = 64,
                InputChannels = isGray ? 1 : 3,
                OutputChannels = isGray ? 1 : 3
            };
        }

        // SAFA v0.5 (Anime / Illustration — 6-channel input)
        if (lower.Contains("safa"))
        {
            int scale = lower.Contains("1x") ? 1 : 2;
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = scale,
                TileAlign = 16,
                InputChannels = 6,
                OutputChannels = 3
            };
        }

        // RT-LDR (HDR / Tone Mapping — fixed 64x64 input/output)
        if (lower.Contains("rt_ldr"))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Restore,
                ScaleFactor = 1,
                TileAlign = 64,
                InputChannels = 3,
                OutputChannels = 3,
                FixedWidth = 64,
                FixedHeight = 64
            };
        }

        // LiveAction SPAN
        if (lower.Contains("liveaction") || lower.Contains("span"))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = 2,
                TileAlign = 8,
                InputChannels = 3,
                OutputChannels = 3
            };
        }

        // DAT / DAT2 / SCHAT / HAT / UltraSharp / Nomos / MOSR (ESRGAN/DAT family)
        if (lower.Contains("dat") || lower.Contains("schat") || lower.Contains("hat"))
        {
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = 4,
                TileAlign = 16,
                InputChannels = 3,
                OutputChannels = 3,
                UseFloat16 = lower.Contains("schat")
            };
        }

        if (lower.Contains("ultrasharp") || lower.Contains("nomos") || lower.Contains("mosr") || lower.Contains("esrgan"))
        {
            int scale = lower.Contains("2x") ? 2 : 4;
            return new ModelTensorSpec
            {
                ModelName = fn,
                TaskKind = ModelTaskKind.Upscale,
                ScaleFactor = scale,
                TileAlign = 8,
                InputChannels = 3,
                OutputChannels = 3
            };
        }

        // General external ONNX model default
        int fallbackScale = lower.Contains("8x") || lower.Contains("_x8") ? 8
                          : lower.Contains("3x") || lower.Contains("_x3") ? 3
                          : lower.Contains("2x") || lower.Contains("_x2") ? 2
                          : lower.Contains("1x") || lower.Contains("_x1") ? 1 : 4;

        return new ModelTensorSpec
        {
            ModelName = fn,
            TaskKind = fallbackScale == 1 ? ModelTaskKind.Restore : ModelTaskKind.Upscale,
            ScaleFactor = fallbackScale,
            TileAlign = 16,
            InputChannels = 3,
            OutputChannels = 3
        };
    }

    /// <summary>
    /// Creates input tensor(s) matching the model from a single-frame image (FP32 / FP16, 1ch / 3ch, NCHW / NHWC).
    /// </summary>
    public static List<NamedOnnxValue> BuildInputTensors(Bitmap tile, ModelTensorSpec spec)
    {
        int w = tile.Width;
        int h = tile.Height;
        int ch = Math.Max(1, spec.InputChannels);
        int[] dims = spec.ChannelLast ? new[] { 1, h, w, ch } : new[] { 1, ch, h, w };

        BitmapData bmpData = tile.LockBits(
            new Rectangle(0, 0, w, h),
            ImageLockMode.ReadOnly,
            PixelFormat.Format24bppRgb);

        try
        {
            var inputs = new List<NamedOnnxValue>();
            if (spec.UseFloat16)
            {
                var tensor = new DenseTensor<Float16>(dims);
                FillSingleBitmapFp16(bmpData, w, h, ch, spec, tensor);
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.InputName, tensor));
            }
            else
            {
                var tensor = new DenseTensor<float>(dims);
                FillSingleBitmapFp32(bmpData, w, h, ch, spec, tensor);
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.InputName, tensor));
            }

            if (!string.IsNullOrEmpty(spec.SecondInputName))
            {
                inputs.Add(BuildSingleRgbValue(spec.SecondInputName!, tile, spec));
            }

            return inputs;
        }
        finally
        {
            tile.UnlockBits(bmpData);
        }
    }

    /// <summary>
    /// Generates zeroed probe tensors without allocating a Bitmap for DXGI VRAM calibration.
    /// </summary>
    public static List<NamedOnnxValue> BuildZeroProbeInputs(ModelTensorSpec spec, int width, int height)
    {
        int ch = Math.Max(1, spec.InputChannels);
        int[] dims = spec.ChannelLast ? new[] { 1, height, width, ch } : new[] { 1, ch, height, width };
        var inputs = new List<NamedOnnxValue>();

        if (spec.UseFloat16)
            inputs.Add(NamedOnnxValue.CreateFromTensor(spec.InputName, new DenseTensor<Float16>(dims)));
        else
            inputs.Add(NamedOnnxValue.CreateFromTensor(spec.InputName, new DenseTensor<float>(dims)));

        if (!string.IsNullOrEmpty(spec.SecondInputName))
        {
            int[] secDims = spec.ChannelLast ? new[] { 1, height, width, 3 } : new[] { 1, 3, height, width };
            if (spec.UseFloat16)
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.SecondInputName!, new DenseTensor<Float16>(secDims)));
            else
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.SecondInputName!, new DenseTensor<float>(secDims)));
        }

        if (!string.IsNullOrEmpty(spec.TimestepInputName))
        {
            if (spec.UseFloat16)
            {
                var t = new DenseTensor<Float16>(new[] { 1, 1, 1, 1 });
                t[0, 0, 0, 0] = (Float16)0.5f;
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.TimestepInputName!, t));
            }
            else
            {
                var t = new DenseTensor<float>(new[] { 1, 1, 1, 1 });
                t[0, 0, 0, 0] = 0.5f;
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.TimestepInputName!, t));
            }
        }

        return inputs;
    }

    /// <summary>
    /// Creates a single input tensor from multiple consecutive video frames (e.g. GameUpV2 15ch = 5 frames, SAFA 6ch = 2 frames) (FP32 / FP16, NCHW / NHWC).
    /// (FP32 / FP16, NCHW / NHWC).
    /// </summary>
    public static List<NamedOnnxValue> BuildMultiFrameInputTensors(IReadOnlyList<Bitmap> frames, ModelTensorSpec spec)
    {
        if (frames.Count == 0)
            throw new ArgumentException("En az bir kare gereklidir.", nameof(frames));
        if (frames.Count == 1)
            return BuildInputTensors(frames[0], spec);

        int w = frames[0].Width;
        int h = frames[0].Height;
        int ch = Math.Max(1, spec.InputChannels);
        int[] dims = spec.ChannelLast ? new[] { 1, h, w, ch } : new[] { 1, ch, h, w };

        var locked = new BitmapData[frames.Count];
        for (int f = 0; f < frames.Count; f++)
            locked[f] = frames[f].LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);

        try
        {
            var inputs = new List<NamedOnnxValue>();
            if (spec.UseFloat16)
            {
                var tensor = new DenseTensor<Float16>(dims);
                FillMultiFrameTensor(locked, w, h, ch, spec, (val, y, x, c) =>
                    SetFp16(tensor, spec.ChannelLast, y, x, c, (Float16)val));
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.InputName, tensor));
            }
            else
            {
                var tensor = new DenseTensor<float>(dims);
                FillMultiFrameTensor(locked, w, h, ch, spec, (val, y, x, c) =>
                    SetFp32(tensor, spec.ChannelLast, y, x, c, val));
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.InputName, tensor));
            }
            return inputs;
        }
        finally
        {
            for (int f = 0; f < frames.Count; f++)
                frames[f].UnlockBits(locked[f]);
        }
    }

    private static unsafe void FillMultiFrameTensor(
        BitmapData[] locked,
        int w,
        int h,
        int ch,
        ModelTensorSpec spec,
        Action<float, int, int, int> writeVal)
    {
        for (int y = 0; y < h; y++)
        {
            for (int c = 0; c < ch; c++)
            {
                int frameIdx = Math.Clamp(c / 3, 0, locked.Length - 1);
                int rgbC = c % 3;
                byte* row = (byte*)locked[frameIdx].Scan0 + y * locked[frameIdx].Stride;
                for (int x = 0; x < w; x++)
                {
                    byte b = row[x * 3];
                    byte g = row[x * 3 + 1];
                    byte r = row[x * 3 + 2];
                    writeVal(NormalizeChannel(b, g, r, rgbC, spec with { InputChannels = 3 }), y, x, c);
                }
            }
        }
    }

    /// <summary>
    /// Creates tensor(s) from two frames for RIFE frame interpolation models (2-input img0/img1 or 7-channel single input + timestep).
    /// </summary>
    public static List<NamedOnnxValue> BuildInterpolationInputs(Bitmap frame0, Bitmap frame1, float timestep, ModelTensorSpec spec)
    {
        int w = frame0.Width;
        int h = frame0.Height;
        var inputs = new List<NamedOnnxValue>();

        if (!string.IsNullOrEmpty(spec.SecondInputName))
        {
            inputs.Add(BuildSingleRgbValue(spec.InputName, frame0, spec));
            inputs.Add(BuildSingleRgbValue(spec.SecondInputName!, frame1, spec));
        }
        else
        {
            // Single-input RIFE (7 channels: I0(3) + I1(3) + timestep(1), or 6 channels: I0(3) + I1(3))
            int ch = Math.Max(6, spec.InputChannels);
            int[] dims = spec.ChannelLast ? new[] { 1, h, w, ch } : new[] { 1, ch, h, w };
            var d0 = frame0.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
            var d1 = frame1.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
            try
            {
                DenseTensor<float>? t32 = spec.UseFloat16 ? null : new DenseTensor<float>(dims);
                DenseTensor<Float16>? t16 = spec.UseFloat16 ? new DenseTensor<Float16>(dims) : null;
                float tVal = spec.NormalizeSigned ? (timestep * 2.0f - 1.0f) : timestep;

                unsafe
                {
                    byte* p0 = (byte*)d0.Scan0;
                    byte* p1 = (byte*)d1.Scan0;
                    var rgbSpec = spec with { InputChannels = 3 };
                    for (int y = 0; y < h; y++)
                    {
                        byte* r0 = p0 + y * d0.Stride;
                        byte* r1 = p1 + y * d1.Stride;
                        for (int x = 0; x < w; x++)
                        {
                            for (int c = 0; c < 3; c++)
                            {
                                float v0 = NormalizeChannel(r0[x * 3], r0[x * 3 + 1], r0[x * 3 + 2], c, rgbSpec);
                                float v1 = NormalizeChannel(r1[x * 3], r1[x * 3 + 1], r1[x * 3 + 2], c, rgbSpec);
                                if (t16 != null)
                                {
                                    SetFp16(t16, spec.ChannelLast, y, x, c, (Float16)v0);
                                    SetFp16(t16, spec.ChannelLast, y, x, c + 3, (Float16)v1);
                                }
                                else
                                {
                                    SetFp32(t32!, spec.ChannelLast, y, x, c, v0);
                                    SetFp32(t32!, spec.ChannelLast, y, x, c + 3, v1);
                                }
                            }

                            if (ch >= 7)
                            {
                                if (t16 != null) SetFp16(t16, spec.ChannelLast, y, x, 6, (Float16)tVal);
                                else SetFp32(t32!, spec.ChannelLast, y, x, 6, tVal);
                            }
                        }
                    }
                }

                inputs.Add(t16 != null
                    ? NamedOnnxValue.CreateFromTensor(spec.InputName, t16)
                    : NamedOnnxValue.CreateFromTensor(spec.InputName, t32!));
            }
            finally
            {
                frame0.UnlockBits(d0);
                frame1.UnlockBits(d1);
            }
        }

        if (!string.IsNullOrEmpty(spec.TimestepInputName))
        {
            if (spec.UseFloat16)
            {
                var tTensor = new DenseTensor<Float16>(new[] { 1, 1, 1, 1 });
                tTensor[0, 0, 0, 0] = (Float16)timestep;
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.TimestepInputName!, tTensor));
            }
            else
            {
                var tTensor = new DenseTensor<float>(new[] { 1, 1, 1, 1 });
                tTensor[0, 0, 0, 0] = timestep;
                inputs.Add(NamedOnnxValue.CreateFromTensor(spec.TimestepInputName!, tTensor));
            }
        }

        return inputs;
    }

    /// <summary>
    /// Converts an ONNX output tensor to a 24bpp RGB Bitmap (FP32 / FP16, 1ch / 3ch, NCHW / NHWC).
    /// </summary>
    public static Bitmap TensorToBitmap(DisposableNamedOnnxValue outputValue, ModelTensorSpec spec)
    {
        if (spec.UseFloat16)
        {
            var t = outputValue.AsTensor<Float16>();
            int outH = spec.ChannelLast ? t.Dimensions[1] : t.Dimensions[2];
            int outW = spec.ChannelLast ? t.Dimensions[2] : t.Dimensions[3];
            int ch = spec.ChannelLast ? t.Dimensions[3] : t.Dimensions[1];
            if (!spec.ChannelLast && t is DenseTensor<Float16> dense)
                return DecodeDenseNchwFp16(dense, outW, outH, ch, spec);
            return DecodeToBitmap(outW, outH, ch, spec, (y, x, c) =>
                (float)(spec.ChannelLast ? t[0, y, x, c] : t[0, c, y, x]));
        }
        else
        {
            var t = outputValue.AsTensor<float>();
            int outH = spec.ChannelLast ? t.Dimensions[1] : t.Dimensions[2];
            int outW = spec.ChannelLast ? t.Dimensions[2] : t.Dimensions[3];
            int ch = spec.ChannelLast ? t.Dimensions[3] : t.Dimensions[1];
            if (!spec.ChannelLast && t is DenseTensor<float> dense)
                return DecodeDenseNchwFp32(dense, outW, outH, ch, spec);
            return DecodeToBitmap(outW, outH, ch, spec, (y, x, c) =>
                spec.ChannelLast ? t[0, y, x, c] : t[0, c, y, x]);
        }
    }

    private static unsafe void FillSingleBitmapFp32(BitmapData bmpData, int w, int h, int ch, ModelTensorSpec spec, DenseTensor<float> tensor)
    {
        if (!spec.ChannelLast && (ch == 3 || ch == 1))
        {
            byte* srcPtr = (byte*)bmpData.Scan0;
            int stride = bmpData.Stride;
            int hw = w * h;
            bool signed = spec.NormalizeSigned;
            bool swapRb = spec.SwapRB;
            const float inv255 = 1.0f / 255.0f;

            fixed (float* dst = tensor.Buffer.Span)
            {
                if (ch == 1)
                {
                    for (int y = 0; y < h; y++)
                    {
                        byte* row = srcPtr + y * stride;
                        float* outRow = dst + y * w;
                        for (int x = 0; x < w; x++)
                        {
                            float v = (0.299f * row[x * 3 + 2] + 0.587f * row[x * 3 + 1] + 0.114f * row[x * 3]) * inv255;
                            outRow[x] = signed ? (v * 2.0f - 1.0f) : v;
                        }
                    }
                }
                else
                {
                    SimdPixelKernels.Bgr24ToNchwFp32(srcPtr, stride, w, h, dst, signed, swapRb);
                }
            }
            return;
        }

        FillTensor(bmpData, w, h, spec, (b, g, r, x, y, c) =>
            SetFp32(tensor, spec.ChannelLast, y, x, c, NormalizeChannel(b, g, r, c, spec)));
    }

    private static unsafe void FillSingleBitmapFp16(BitmapData bmpData, int w, int h, int ch, ModelTensorSpec spec, DenseTensor<Float16> tensor)
    {
        if (!spec.ChannelLast && (ch == 3 || ch == 1))
        {
            byte* srcPtr = (byte*)bmpData.Scan0;
            int stride = bmpData.Stride;
            int hw = w * h;
            bool signed = spec.NormalizeSigned;
            bool swapRb = spec.SwapRB;
            const float inv255 = 1.0f / 255.0f;

            fixed (Float16* dst = tensor.Buffer.Span)
            {
                if (ch == 1)
                {
                    for (int y = 0; y < h; y++)
                    {
                        byte* row = srcPtr + y * stride;
                        Float16* outRow = dst + y * w;
                        for (int x = 0; x < w; x++)
                        {
                            float v = (0.299f * row[x * 3 + 2] + 0.587f * row[x * 3 + 1] + 0.114f * row[x * 3]) * inv255;
                            outRow[x] = (Float16)(signed ? (v * 2.0f - 1.0f) : v);
                        }
                    }
                }
                else
                {
                    SimdPixelKernels.Bgr24ToNchwFp16(srcPtr, stride, w, h, (ushort*)dst, signed, swapRb);
                }
            }
            return;
        }

        FillTensor(bmpData, w, h, spec, (b, g, r, x, y, c) =>
            SetFp16(tensor, spec.ChannelLast, y, x, c, (Float16)NormalizeChannel(b, g, r, c, spec)));
    }

    private static unsafe Bitmap DecodeDenseNchwFp32(DenseTensor<float> tensor, int outW, int outH, int ch, ModelTensorSpec spec)
    {
        Bitmap outBmp = new Bitmap(outW, outH, PixelFormat.Format24bppRgb);
        BitmapData outData = outBmp.LockBits(new Rectangle(0, 0, outW, outH), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            byte* outPtr = (byte*)outData.Scan0;
            int outStride = outData.Stride;
            int hw = outW * outH;
            bool signed = spec.NormalizeSigned;
            bool swapRb = spec.SwapRB;

            fixed (float* src = tensor.Buffer.Span)
            {
                if (ch == 1)
                {
                    for (int y = 0; y < outH; y++)
                    {
                        byte* row = outPtr + y * outStride;
                        float* inRow = src + y * outW;
                        for (int x = 0; x < outW; x++)
                        {
                            float v = signed ? ((inRow[x] + 1.0f) * 127.5f) : (inRow[x] * 255.0f);
                            byte gray = (byte)(v <= 0f ? 0 : v >= 255f ? 255 : (int)(v + 0.5f));
                            row[x * 3] = gray;
                            row[x * 3 + 1] = gray;
                            row[x * 3 + 2] = gray;
                        }
                    }
                }
                else
                {
                    SimdPixelKernels.NchwFp32ToBgr24(src, outW, outH, outPtr, outStride, signed, swapRb);
                }
            }
        }
        finally
        {
            outBmp.UnlockBits(outData);
        }
        return outBmp;
    }

    private static unsafe Bitmap DecodeDenseNchwFp16(DenseTensor<Float16> tensor, int outW, int outH, int ch, ModelTensorSpec spec)
    {
        Bitmap outBmp = new Bitmap(outW, outH, PixelFormat.Format24bppRgb);
        BitmapData outData = outBmp.LockBits(new Rectangle(0, 0, outW, outH), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            byte* outPtr = (byte*)outData.Scan0;
            int outStride = outData.Stride;
            int hw = outW * outH;
            bool signed = spec.NormalizeSigned;
            bool swapRb = spec.SwapRB;

            fixed (Float16* src = tensor.Buffer.Span)
            {
                if (ch == 1)
                {
                    for (int y = 0; y < outH; y++)
                    {
                        byte* row = outPtr + y * outStride;
                        Float16* inRow = src + y * outW;
                        for (int x = 0; x < outW; x++)
                        {
                            float raw = (float)inRow[x];
                            float v = signed ? ((raw + 1.0f) * 127.5f) : (raw * 255.0f);
                            byte gray = (byte)(v <= 0f ? 0 : v >= 255f ? 255 : (int)(v + 0.5f));
                            row[x * 3] = gray;
                            row[x * 3 + 1] = gray;
                            row[x * 3 + 2] = gray;
                        }
                    }
                }
                else
                {
                    SimdPixelKernels.NchwFp16ToBgr24((ushort*)src, outW, outH, outPtr, outStride, signed, swapRb);
                }
            }
        }
        finally
        {
            outBmp.UnlockBits(outData);
        }
        return outBmp;
    }

    private static NamedOnnxValue BuildSingleRgbValue(string name, Bitmap bmp, ModelTensorSpec spec)
    {
        int w = bmp.Width;
        int h = bmp.Height;
        int[] dims = spec.ChannelLast ? new[] { 1, h, w, 3 } : new[] { 1, 3, h, w };
        BitmapData d = bmp.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        try
        {
            var tensor = new DenseTensor<float>(dims);
            FillTensor(d, w, h, spec with { InputChannels = 3 }, (b, g, r, x, y, c) =>
                SetFp32(tensor, spec.ChannelLast, y, x, c, NormalizeChannel(b, g, r, c, spec)));
            return NamedOnnxValue.CreateFromTensor(name, tensor);
        }
        finally
        {
            bmp.UnlockBits(d);
        }
    }

    private static Bitmap DecodeToBitmap(int outW, int outH, int ch, ModelTensorSpec spec, Func<int, int, int, float> readVal)
    {
        Bitmap outBmp = new Bitmap(outW, outH, PixelFormat.Format24bppRgb);
        BitmapData outData = outBmp.LockBits(new Rectangle(0, 0, outW, outH), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            unsafe
            {
                byte* outPtr = (byte*)outData.Scan0;
                int outStride = outData.Stride;

                for (int y = 0; y < outH; y++)
                {
                    byte* row = outPtr + y * outStride;
                    for (int x = 0; x < outW; x++)
                    {
                        if (ch == 1)
                        {
                            float v = Denormalize(readVal(y, x, 0), spec);
                            byte gray = (byte)Math.Clamp(v, 0f, 255f);
                            row[x * 3] = gray;
                            row[x * 3 + 1] = gray;
                            row[x * 3 + 2] = gray;
                        }
                        else
                        {
                            float c0 = Denormalize(readVal(y, x, 0), spec);
                            float c1 = Denormalize(readVal(y, x, 1), spec);
                            float c2 = Denormalize(readVal(y, x, 2), spec);

                            byte r = (byte)Math.Clamp(spec.SwapRB ? c2 : c0, 0f, 255f);
                            byte g = (byte)Math.Clamp(c1, 0f, 255f);
                            byte b = (byte)Math.Clamp(spec.SwapRB ? c0 : c2, 0f, 255f);

                            row[x * 3 + 2] = r;
                            row[x * 3 + 1] = g;
                            row[x * 3] = b;
                        }
                    }
                }
            }
        }
        finally
        {
            outBmp.UnlockBits(outData);
        }
        return outBmp;
    }

    private static unsafe void FillTensor(BitmapData bmpData, int w, int h, ModelTensorSpec spec, Action<byte, byte, byte, int, int, int> writePixel)
    {
        byte* ptr = (byte*)bmpData.Scan0;
        int stride = bmpData.Stride;
        int ch = Math.Max(1, spec.InputChannels);

        for (int y = 0; y < h; y++)
        {
            byte* row = ptr + y * stride;
            for (int x = 0; x < w; x++)
            {
                byte b = row[x * 3];
                byte g = row[x * 3 + 1];
                byte r = row[x * 3 + 2];
                for (int c = 0; c < ch; c++)
                    writePixel(b, g, r, x, y, c);
            }
        }
    }

    private static float NormalizeChannel(byte b, byte g, byte r, int c, ModelTensorSpec spec)
    {
        // In 7-channel RIFE models, the 7th channel (c == 6) is the timestep (0.5f)
        if (spec.InputChannels == 7 && c == 6)
            return 0.5f;

        int rgbC = c % 3;
        float val;
        if (spec.InputChannels == 1)
            val = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;
        else if (spec.SwapRB)
            val = (rgbC == 0 ? b : rgbC == 1 ? g : r) / 255.0f;
        else
            val = (rgbC == 0 ? r : rgbC == 1 ? g : b) / 255.0f;

        return spec.NormalizeSigned ? (val * 2.0f - 1.0f) : val;
    }

    private static float Denormalize(float v, ModelTensorSpec spec)
    {
        if (spec.NormalizeSigned)
            v = (v + 1.0f) * 0.5f;
        return v * 255.0f;
    }

    private static void SetFp32(DenseTensor<float> t, bool channelLast, int y, int x, int c, float val)
    {
        if (channelLast) t[0, y, x, c] = val;
        else t[0, c, y, x] = val;
    }

    private static void SetFp16(DenseTensor<Float16> t, bool channelLast, int y, int x, int c, Float16 val)
    {
        if (channelLast) t[0, y, x, c] = val;
        else t[0, c, y, x] = val;
    }

    // ==================== ALPHA-SAFE (TRANSPARENCY PRESERVATION & EDGE BLEEDING) ====================

    /// <summary>
    /// If the image has real transparency (Alpha &lt; 255):
    /// 1) Extracts the alpha channel as a separate grayscale mask,
    /// 2) Fills the black void under transparent (A == 0) pixels with neighboring opaque edge colors (Color Bleeding).
    /// This prevents black halos/edge artifacts on UV textures and transparent PNGs.
    /// </summary>
    public static bool TryPrepareAlphaSafe(Bitmap source, out Bitmap rgbPrepared, out Bitmap? alphaMask, int bleedPasses = 8)
    {
        if (!Image.IsAlphaPixelFormat(source.PixelFormat))
        {
            rgbPrepared = source;
            alphaMask = null;
            return false;
        }

        int w = source.Width;
        int h = source.Height;
        int count = w * h;

        byte[] rArr = new byte[count];
        byte[] gArr = new byte[count];
        byte[] bArr = new byte[count];
        byte[] aArr = new byte[count];
        bool[] opaque = new bool[count];
        bool hasTransparency = false;

        using (var argb = source.PixelFormat == PixelFormat.Format32bppArgb
            ? (Bitmap)source.Clone()
            : source.Clone(new Rectangle(0, 0, w, h), PixelFormat.Format32bppArgb))
        {
            BitmapData data = argb.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
            try
            {
                unsafe
                {
                    byte* ptr = (byte*)data.Scan0;
                    for (int y = 0; y < h; y++)
                    {
                        byte* row = ptr + y * data.Stride;
                        int rowOffset = y * w;
                        for (int x = 0; x < w; x++)
                        {
                            int idx = rowOffset + x;
                            byte b = row[x * 4];
                            byte g = row[x * 4 + 1];
                            byte r = row[x * 4 + 2];
                            byte a = row[x * 4 + 3];

                            bArr[idx] = b;
                            gArr[idx] = g;
                            rArr[idx] = r;
                            aArr[idx] = a;
                            if (a < 255) hasTransparency = true;
                            opaque[idx] = a > 0;
                        }
                    }
                }
            }
            finally
            {
                argb.UnlockBits(data);
            }
        }

        if (!hasTransparency)
        {
            rgbPrepared = source;
            alphaMask = null;
            return false;
        }

        // Multi-pass edge color bleeding
        bool[] nextOpaque = (bool[])opaque.Clone();
        byte[] nextR = (byte[])rArr.Clone();
        byte[] nextG = (byte[])gArr.Clone();
        byte[] nextB = (byte[])bArr.Clone();

        for (int pass = 0; pass < bleedPasses; pass++)
        {
            bool changed = false;
            for (int y = 0; y < h; y++)
            {
                int rowOffset = y * w;
                for (int x = 0; x < w; x++)
                {
                    int idx = rowOffset + x;
                    if (opaque[idx]) continue;

                    int sumR = 0, sumG = 0, sumB = 0, nCount = 0;
                    for (int dy = -1; dy <= 1; dy++)
                    {
                        int ny = y + dy;
                        if (ny < 0 || ny >= h) continue;
                        int nRow = ny * w;
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            if (dx == 0 && dy == 0) continue;
                            int nx = x + dx;
                            if (nx < 0 || nx >= w) continue;
                            int nIdx = nRow + nx;
                            if (!opaque[nIdx]) continue;

                            sumR += rArr[nIdx];
                            sumG += gArr[nIdx];
                            sumB += bArr[nIdx];
                            nCount++;
                        }
                    }

                    if (nCount > 0)
                    {
                        nextR[idx] = (byte)(sumR / nCount);
                        nextG[idx] = (byte)(sumG / nCount);
                        nextB[idx] = (byte)(sumB / nCount);
                        nextOpaque[idx] = true;
                        changed = true;
                    }
                }
            }

            if (!changed) break;
            Array.Copy(nextR, rArr, count);
            Array.Copy(nextG, gArr, count);
            Array.Copy(nextB, bArr, count);
            Array.Copy(nextOpaque, opaque, count);
        }

        rgbPrepared = new Bitmap(w, h, PixelFormat.Format24bppRgb);
        alphaMask = new Bitmap(w, h, PixelFormat.Format24bppRgb);

        BitmapData rgbData = rgbPrepared.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        BitmapData aData = alphaMask.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format24bppRgb);
        try
        {
            unsafe
            {
                byte* rgbPtr = (byte*)rgbData.Scan0;
                byte* aPtr = (byte*)aData.Scan0;
                for (int y = 0; y < h; y++)
                {
                    byte* rgbRow = rgbPtr + y * rgbData.Stride;
                    byte* aRow = aPtr + y * aData.Stride;
                    int rowOffset = y * w;
                    for (int x = 0; x < w; x++)
                    {
                        int idx = rowOffset + x;
                        rgbRow[x * 3] = bArr[idx];
                        rgbRow[x * 3 + 1] = gArr[idx];
                        rgbRow[x * 3 + 2] = rArr[idx];

                        byte a = aArr[idx];
                        aRow[x * 3] = a;
                        aRow[x * 3 + 1] = a;
                        aRow[x * 3 + 2] = a;
                    }
                }
            }
        }
        finally
        {
            rgbPrepared.UnlockBits(rgbData);
            alphaMask.UnlockBits(aData);
        }

        AppLogger.Info("Alpha-Safe modu aktif: {0}x{1} şeffaf görsel kenar taşırma ile hazırlandı.", w, h);
        return true;
    }

    /// <summary>
    /// Merges the upscaled RGB output and target-sized AI Alpha output pixel by pixel into 32-bit ARGB.
    /// Each pixel's alpha channel is written directly to the new RGBA buffer (no compositing onto an opaque background).
    /// </summary>
    public static Bitmap ComposeAlphaResult(Bitmap upscaledRgb, Bitmap upscaledAlpha, int targetWidth, int targetHeight)
    {
        Bitmap? resizedAlpha = null;
        Bitmap alphaSource = upscaledAlpha;
        if (upscaledAlpha.Width != targetWidth || upscaledAlpha.Height != targetHeight)
        {
            resizedAlpha = new Bitmap(targetWidth, targetHeight, PixelFormat.Format24bppRgb);
            using var g = Graphics.FromImage(resizedAlpha);
            HalloweenTheme.ConfigureHighQualityGraphics(g, highQualitySampling: true);
            g.DrawImage(upscaledAlpha, new Rectangle(0, 0, targetWidth, targetHeight));
            alphaSource = resizedAlpha;
        }

        var result = new Bitmap(targetWidth, targetHeight, PixelFormat.Format32bppArgb);
        BitmapData rgbData = upscaledRgb.LockBits(new Rectangle(0, 0, targetWidth, targetHeight), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        BitmapData aData = alphaSource.LockBits(new Rectangle(0, 0, targetWidth, targetHeight), ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        BitmapData outData = result.LockBits(new Rectangle(0, 0, targetWidth, targetHeight), ImageLockMode.WriteOnly, PixelFormat.Format32bppArgb);

        try
        {
            unsafe
            {
                byte* rgbPtr = (byte*)rgbData.Scan0;
                byte* aPtr = (byte*)aData.Scan0;
                byte* outPtr = (byte*)outData.Scan0;

                for (int y = 0; y < targetHeight; y++)
                {
                    byte* rgbRow = rgbPtr + y * rgbData.Stride;
                    byte* aRow = aPtr + y * aData.Stride;
                    byte* outRow = outPtr + y * outData.Stride;

                    for (int x = 0; x < targetWidth; x++)
                    {
                        byte alpha = (byte)((aRow[x * 3] + aRow[x * 3 + 1] + aRow[x * 3 + 2]) / 3);
                        outRow[x * 4] = rgbRow[x * 3];         // B
                        outRow[x * 4 + 1] = rgbRow[x * 3 + 1]; // G
                        outRow[x * 4 + 2] = rgbRow[x * 3 + 2]; // R
                        outRow[x * 4 + 3] = alpha;             // A (true transparency channel)
                    }
                }
            }
        }
        finally
        {
            upscaledRgb.UnlockBits(rgbData);
            alphaSource.UnlockBits(aData);
            result.UnlockBits(outData);
            resizedAlpha?.Dispose();
        }

        return result;
    }

    // ==================== ZERO-BITMAP RAW MEMORY VIDEO PIPELINE (8-BIT & TRUE 10/16-BIT) ====================

    /// <summary>
    /// Creates an ONNX input tensor (FP32 / FP16, NCHW / NHWC) directly from a raw RGBA32 byte[] frame with edge-replicated cropping, without allocating a Bitmap.
    /// (FP32 / FP16, NCHW / NHWC).
    /// </summary>
    public static List<NamedOnnxValue> BuildInputTensorsFromRgba32(
        byte[] rgba32,
        int imgWidth,
        int imgHeight,
        int padStartX,
        int padStartY,
        int cropW,
        int cropH,
        int alignedW,
        int alignedH,
        ModelTensorSpec spec)
    {
        return BuildPooledInputTensorsFromRgba32(
            rgba32, imgWidth, imgHeight, padStartX, padStartY, cropW, cropH, alignedW, alignedH, spec,
            out _, out _);
    }

    /// <summary>
    /// Produces a zero-LOH input tensor backed by ArrayPool&lt;float&gt; / ArrayPool&lt;Float16&gt;;
    /// the caller can return the rented array to the pool after inference (prevents GC Gen2/LOH stalls).
    /// </summary>
    public static List<NamedOnnxValue> BuildPooledInputTensorsFromRgba32(
        byte[] rgba32,
        int imgWidth,
        int imgHeight,
        int padStartX,
        int padStartY,
        int cropW,
        int cropH,
        int alignedW,
        int alignedH,
        ModelTensorSpec spec,
        out float[]? rentedFp32,
        out Float16[]? rentedFp16)
    {
        int ch = Math.Max(1, spec.InputChannels);
        int[] dims = spec.ChannelLast ? new[] { 1, alignedH, alignedW, ch } : new[] { 1, ch, alignedH, alignedW };
        bool signed = spec.NormalizeSigned;
        bool swapRb = spec.SwapRB;
        bool chLast = spec.ChannelLast;
        int hw = alignedW * alignedH;
        int elemCount = hw * ch;
        const float inv255 = 1f / 255f;

        rentedFp32 = null;
        rentedFp16 = null;

        if (spec.UseFloat16)
        {
            rentedFp16 = System.Buffers.ArrayPool<Float16>.Shared.Rent(elemCount);
            var backing = rentedFp16;
            Parallel.For(0, alignedH, CpuTopologyScheduler.EngineParallelOptions, y =>
            {
                int sy = Math.Clamp(padStartY + Math.Min(y, cropH - 1), 0, imgHeight - 1);
                int srcRowBase = sy * imgWidth * 4;
                for (int x = 0; x < alignedW; x++)
                {
                    int sx = Math.Clamp(padStartX + Math.Min(x, cropW - 1), 0, imgWidth - 1);
                    int sp = srcRowBase + sx * 4;
                    float r = rgba32[sp] * inv255;
                    float g = rgba32[sp + 1] * inv255;
                    float b = rgba32[sp + 2] * inv255;
                    if (signed) { r = r * 2f - 1f; g = g * 2f - 1f; b = b * 2f - 1f; }
                    if (swapRb) (r, b) = (b, r);

                    if (ch == 1)
                    {
                        float gray = 0.299f * r + 0.587f * g + 0.114f * b;
                        backing[y * alignedW + x] = (Float16)gray;
                    }
                    else if (chLast)
                    {
                        int dp = (y * alignedW + x) * ch;
                        backing[dp] = (Float16)r;
                        backing[dp + 1] = (Float16)g;
                        backing[dp + 2] = (Float16)b;
                    }
                    else
                    {
                        int idx = y * alignedW + x;
                        backing[idx] = (Float16)r;
                        backing[hw + idx] = (Float16)g;
                        backing[hw * 2 + idx] = (Float16)b;
                    }
                }
            });
            var tensor = new DenseTensor<Float16>(rentedFp16.AsMemory(0, elemCount), dims);
            return new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(spec.InputName, tensor) };
        }
        else
        {
            rentedFp32 = System.Buffers.ArrayPool<float>.Shared.Rent(elemCount);
            var backing = rentedFp32;
            Parallel.For(0, alignedH, CpuTopologyScheduler.EngineParallelOptions, y =>
            {
                int sy = Math.Clamp(padStartY + Math.Min(y, cropH - 1), 0, imgHeight - 1);
                int srcRowBase = sy * imgWidth * 4;
                for (int x = 0; x < alignedW; x++)
                {
                    int sx = Math.Clamp(padStartX + Math.Min(x, cropW - 1), 0, imgWidth - 1);
                    int sp = srcRowBase + sx * 4;
                    float r = rgba32[sp] * inv255;
                    float g = rgba32[sp + 1] * inv255;
                    float b = rgba32[sp + 2] * inv255;
                    if (signed) { r = r * 2f - 1f; g = g * 2f - 1f; b = b * 2f - 1f; }
                    if (swapRb) (r, b) = (b, r);

                    if (ch == 1)
                    {
                        backing[y * alignedW + x] = 0.299f * r + 0.587f * g + 0.114f * b;
                    }
                    else if (chLast)
                    {
                        int dp = (y * alignedW + x) * ch;
                        backing[dp] = r;
                        backing[dp + 1] = g;
                        backing[dp + 2] = b;
                    }
                    else
                    {
                        int idx = y * alignedW + x;
                        backing[idx] = r;
                        backing[hw + idx] = g;
                        backing[hw * 2 + idx] = b;
                    }
                }
            });
            var tensor = new DenseTensor<float>(rentedFp32.AsMemory(0, elemCount), dims);
            return new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(spec.InputName, tensor) };
        }
    }

    /// <summary>
    /// Writes the ONNX FP32/FP16 output tensor directly to a 16-bit/channel RGBA64LE (ushort[]) buffer without truncating to 8-bit.
    /// </summary>
    public static void WriteTensorToRgba64(
        DisposableNamedOnnxValue outputValue,
        ModelTensorSpec spec,
        ushort[] dstRgba64,
        int dstWidth,
        int dstHeight,
        int srcOffsetX,
        int srcOffsetY,
        int dstOffsetX,
        int dstOffsetY,
        int copyW,
        int copyH)
    {
        bool signed = spec.NormalizeSigned;
        bool swapRb = spec.SwapRB;
        bool chLast = spec.ChannelLast;

        if (outputValue.Value is Tensor<Float16> t16)
        {
            var dims = t16.Dimensions;
            int outH = chLast ? dims[1] : dims[2];
            int outW = chLast ? dims[2] : dims[3];
            int outC = chLast ? dims[3] : dims[1];
            var dense = t16 as DenseTensor<Float16> ?? t16.ToDenseTensor();
            var buf = dense.Buffer;
            int hw = outW * outH;
            int validH = Math.Min(copyH, Math.Min(outH - srcOffsetY, dstHeight - dstOffsetY));
            int validW = Math.Min(copyW, Math.Min(outW - srcOffsetX, dstWidth - dstOffsetX));

            Parallel.For(0, Math.Max(0, validH), CpuTopologyScheduler.EngineParallelOptions, row =>
            {
                var span = buf.Span;
                int sy = srcOffsetY + row;
                int dy = dstOffsetY + row;
                int dstRowBase = (dy * dstWidth + dstOffsetX) * 4;
                for (int col = 0; col < validW; col++)
                {
                    int sx = srcOffsetX + col;
                    float r, g, b;
                    if (outC == 1)
                    {
                        r = g = b = (float)span[sy * outW + sx];
                    }
                    else if (chLast)
                    {
                        int p = (sy * outW + sx) * outC;
                        r = (float)span[p];
                        g = (float)span[p + 1];
                        b = (float)span[p + 2];
                    }
                    else
                    {
                        int idx = sy * outW + sx;
                        r = (float)span[idx];
                        g = (float)span[hw + idx];
                        b = (float)span[hw * 2 + idx];
                    }
                    if (signed) { r = (r + 1f) * 0.5f; g = (g + 1f) * 0.5f; b = (b + 1f) * 0.5f; }
                    if (swapRb) (r, b) = (b, r);
                    int dp = dstRowBase + col * 4;
                    dstRgba64[dp] = (ushort)Math.Clamp((int)MathF.Round(r * 65535f), 0, 65535);
                    dstRgba64[dp + 1] = (ushort)Math.Clamp((int)MathF.Round(g * 65535f), 0, 65535);
                    dstRgba64[dp + 2] = (ushort)Math.Clamp((int)MathF.Round(b * 65535f), 0, 65535);
                    dstRgba64[dp + 3] = 65535;
                }
            });
        }
        else
        {
            var t32 = outputValue.AsTensor<float>();
            var dims = t32.Dimensions;
            int outH = chLast ? dims[1] : dims[2];
            int outW = chLast ? dims[2] : dims[3];
            int outC = chLast ? dims[3] : dims[1];
            var dense = t32 as DenseTensor<float> ?? t32.ToDenseTensor();
            var buf = dense.Buffer;
            int hw = outW * outH;
            int validH = Math.Min(copyH, Math.Min(outH - srcOffsetY, dstHeight - dstOffsetY));
            int validW = Math.Min(copyW, Math.Min(outW - srcOffsetX, dstWidth - dstOffsetX));

            Parallel.For(0, Math.Max(0, validH), CpuTopologyScheduler.EngineParallelOptions, row =>
            {
                var span = buf.Span;
                int sy = srcOffsetY + row;
                int dy = dstOffsetY + row;
                int dstRowBase = (dy * dstWidth + dstOffsetX) * 4;
                for (int col = 0; col < validW; col++)
                {
                    int sx = srcOffsetX + col;
                    float r, g, b;
                    if (outC == 1)
                    {
                        r = g = b = span[sy * outW + sx];
                    }
                    else if (chLast)
                    {
                        int p = (sy * outW + sx) * outC;
                        r = span[p];
                        g = span[p + 1];
                        b = span[p + 2];
                    }
                    else
                    {
                        int idx = sy * outW + sx;
                        r = span[idx];
                        g = span[hw + idx];
                        b = span[hw * 2 + idx];
                    }
                    if (signed) { r = (r + 1f) * 0.5f; g = (g + 1f) * 0.5f; b = (b + 1f) * 0.5f; }
                    if (swapRb) (r, b) = (b, r);
                    int dp = dstRowBase + col * 4;
                    dstRgba64[dp] = (ushort)Math.Clamp((int)MathF.Round(r * 65535f), 0, 65535);
                    dstRgba64[dp + 1] = (ushort)Math.Clamp((int)MathF.Round(g * 65535f), 0, 65535);
                    dstRgba64[dp + 2] = (ushort)Math.Clamp((int)MathF.Round(b * 65535f), 0, 65535);
                    dstRgba64[dp + 3] = 65535;
                }
            });
        }
    }

    /// <summary>
    /// Writes the ONNX FP32/FP16 output tensor directly to a raw 8-bit RGBA32 byte[] buffer without creating a Bitmap.
    /// </summary>
    public static void WriteTensorToRgba32(
        DisposableNamedOnnxValue outputValue,
        ModelTensorSpec spec,
        byte[] dstRgba32,
        int dstWidth,
        int dstHeight,
        int srcOffsetX,
        int srcOffsetY,
        int dstOffsetX,
        int dstOffsetY,
        int copyW,
        int copyH)
    {
        bool signed = spec.NormalizeSigned;
        bool swapRb = spec.SwapRB;
        bool chLast = spec.ChannelLast;

        if (outputValue.Value is Tensor<Float16> t16)
        {
            var dims = t16.Dimensions;
            int outH = chLast ? dims[1] : dims[2];
            int outW = chLast ? dims[2] : dims[3];
            int outC = chLast ? dims[3] : dims[1];
            var dense = t16 as DenseTensor<Float16> ?? t16.ToDenseTensor();
            var buf = dense.Buffer;
            int hw = outW * outH;
            int validH = Math.Min(copyH, Math.Min(outH - srcOffsetY, dstHeight - dstOffsetY));
            int validW = Math.Min(copyW, Math.Min(outW - srcOffsetX, dstWidth - dstOffsetX));

            Parallel.For(0, Math.Max(0, validH), CpuTopologyScheduler.EngineParallelOptions, row =>
            {
                var span = buf.Span;
                int sy = srcOffsetY + row;
                int dy = dstOffsetY + row;
                int dstRowBase = (dy * dstWidth + dstOffsetX) * 4;
                for (int col = 0; col < validW; col++)
                {
                    int sx = srcOffsetX + col;
                    float r, g, b;
                    if (outC == 1) { r = g = b = (float)span[sy * outW + sx]; }
                    else if (chLast) { int p = (sy * outW + sx) * outC; r = (float)span[p]; g = (float)span[p + 1]; b = (float)span[p + 2]; }
                    else { int idx = sy * outW + sx; r = (float)span[idx]; g = (float)span[hw + idx]; b = (float)span[hw * 2 + idx]; }
                    if (signed) { r = (r + 1f) * 0.5f; g = (g + 1f) * 0.5f; b = (b + 1f) * 0.5f; }
                    if (swapRb) (r, b) = (b, r);
                    int dp = dstRowBase + col * 4;
                    dstRgba32[dp] = (byte)Math.Clamp((int)MathF.Round(r * 255f), 0, 255);
                    dstRgba32[dp + 1] = (byte)Math.Clamp((int)MathF.Round(g * 255f), 0, 255);
                    dstRgba32[dp + 2] = (byte)Math.Clamp((int)MathF.Round(b * 255f), 0, 255);
                    dstRgba32[dp + 3] = 255;
                }
            });
        }
        else
        {
            var t32 = outputValue.AsTensor<float>();
            var dims = t32.Dimensions;
            int outH = chLast ? dims[1] : dims[2];
            int outW = chLast ? dims[2] : dims[3];
            int outC = chLast ? dims[3] : dims[1];
            var dense = t32 as DenseTensor<float> ?? t32.ToDenseTensor();
            var buf = dense.Buffer;
            int hw = outW * outH;
            int validH = Math.Min(copyH, Math.Min(outH - srcOffsetY, dstHeight - dstOffsetY));
            int validW = Math.Min(copyW, Math.Min(outW - srcOffsetX, dstWidth - dstOffsetX));

            Parallel.For(0, Math.Max(0, validH), CpuTopologyScheduler.EngineParallelOptions, row =>
            {
                var span = buf.Span;
                int sy = srcOffsetY + row;
                int dy = dstOffsetY + row;
                int dstRowBase = (dy * dstWidth + dstOffsetX) * 4;
                for (int col = 0; col < validW; col++)
                {
                    int sx = srcOffsetX + col;
                    float r, g, b;
                    if (outC == 1) { r = g = b = span[sy * outW + sx]; }
                    else if (chLast) { int p = (sy * outW + sx) * outC; r = span[p]; g = span[p + 1]; b = span[p + 2]; }
                    else { int idx = sy * outW + sx; r = span[idx]; g = span[hw + idx]; b = span[hw * 2 + idx]; }
                    if (signed) { r = (r + 1f) * 0.5f; g = (g + 1f) * 0.5f; b = (b + 1f) * 0.5f; }
                    if (swapRb) (r, b) = (b, r);
                    int dp = dstRowBase + col * 4;
                    dstRgba32[dp] = (byte)Math.Clamp((int)MathF.Round(r * 255f), 0, 255);
                    dstRgba32[dp + 1] = (byte)Math.Clamp((int)MathF.Round(g * 255f), 0, 255);
                    dstRgba32[dp + 2] = (byte)Math.Clamp((int)MathF.Round(b * 255f), 0, 255);
                    dstRgba32[dp + 3] = 255;
                }
            });
        }
    }

    public static void ResizeRgba64Bilinear(ushort[] src, int srcW, int srcH, ushort[] dst, int dstW, int dstH)
    {
        float scaleX = (float)srcW / dstW;
        float scaleY = (float)srcH / dstH;
        Parallel.For(0, dstH, CpuTopologyScheduler.EngineParallelOptions, y =>
        {
            float fy = (y + 0.5f) * scaleY - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, srcH - 1);
            int y1 = Math.Min(y0 + 1, srcH - 1);
            float wy = Math.Clamp(fy - y0, 0f, 1f);
            float iwy = 1f - wy;
            int dstRow = y * dstW * 4;
            int row0 = y0 * srcW * 4;
            int row1 = y1 * srcW * 4;
            for (int x = 0; x < dstW; x++)
            {
                float fx = (x + 0.5f) * scaleX - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, srcW - 1);
                int x1 = Math.Min(x0 + 1, srcW - 1);
                float wx = Math.Clamp(fx - x0, 0f, 1f);
                float iwx = 1f - wx;

                int p00 = row0 + x0 * 4;
                int p10 = row0 + x1 * 4;
                int p01 = row1 + x0 * 4;
                int p11 = row1 + x1 * 4;
                int dp = dstRow + x * 4;

                for (int c = 0; c < 3; c++)
                {
                    float top = src[p00 + c] * iwx + src[p10 + c] * wx;
                    float bot = src[p01 + c] * iwx + src[p11 + c] * wx;
                    dst[dp + c] = (ushort)Math.Clamp((int)MathF.Round(top * iwy + bot * wy), 0, 65535);
                }
                dst[dp + 3] = 65535;
            }
        });
    }

    public static void ResizeRgba32Bilinear(byte[] src, int srcW, int srcH, byte[] dst, int dstW, int dstH)
    {
        float scaleX = (float)srcW / dstW;
        float scaleY = (float)srcH / dstH;
        Parallel.For(0, dstH, CpuTopologyScheduler.EngineParallelOptions, y =>
        {
            float fy = (y + 0.5f) * scaleY - 0.5f;
            int y0 = Math.Clamp((int)MathF.Floor(fy), 0, srcH - 1);
            int y1 = Math.Min(y0 + 1, srcH - 1);
            float wy = Math.Clamp(fy - y0, 0f, 1f);
            float iwy = 1f - wy;
            int dstRow = y * dstW * 4;
            int row0 = y0 * srcW * 4;
            int row1 = y1 * srcW * 4;
            for (int x = 0; x < dstW; x++)
            {
                float fx = (x + 0.5f) * scaleX - 0.5f;
                int x0 = Math.Clamp((int)MathF.Floor(fx), 0, srcW - 1);
                int x1 = Math.Min(x0 + 1, srcW - 1);
                float wx = Math.Clamp(fx - x0, 0f, 1f);
                float iwx = 1f - wx;

                int p00 = row0 + x0 * 4;
                int p10 = row0 + x1 * 4;
                int p01 = row1 + x0 * 4;
                int p11 = row1 + x1 * 4;
                int dp = dstRow + x * 4;

                for (int c = 0; c < 3; c++)
                {
                    float top = src[p00 + c] * iwx + src[p10 + c] * wx;
                    float bot = src[p01 + c] * iwx + src[p11 + c] * wx;
                    dst[dp + c] = (byte)Math.Clamp((int)MathF.Round(top * iwy + bot * wy), 0, 255);
                }
                dst[dp + 3] = 255;
            }
        });
    }
}
