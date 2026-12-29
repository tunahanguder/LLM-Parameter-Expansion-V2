# Küçük Dil Modellerinde Parametre Artırım Yöntemlerinin Karşılaştırmalı Analizi

Tunahan Güder, Yıldız Teknik Üniversitesi, Kollektif Öğrenme

Qwen3.5-0.8B modelinin dil bileşenini yaklaşık 752 milyondan 1,5 milyar parametreye genişlettim. M00 başlangıç modeli, M01 derinlik, M02 MLP genişliği, M03 simetrik ve M04 pertürbasyonlu HyperCloning deneyidir.

## Sonuçları inceleme

Python 3 ile depo kökünden `python analysis/summary.py` komutunu çalıştırın. GPU veya ek paket gerekmez. Betik, rapordaki ilk grubun özet sayılarını analysis/results.csv dosyasından okur. Yeni model tahmini üretmez.

10 milyon tokenlık deneyde modeller M00'ın son FineMath doğrulama kaybına (1,50689272) tahminen %47–52 daha az tokenla ulaştı. Tasarruf hesabı her modelin doğrusal ara değerlemeyle tahmin edilen ilk eşik geçişini M00'ın 8,19 milyon tokenlık geçişiyle karşılaştırır. CPT ve LoRA sonrası M02, GSM8K'de 789/1319, M00 ise 783/1319 doğru yanıt verdi. Tek koşu bu farkın genellenebildiğini göstermez.

## Kaynak kod ve kapsam

- src/expansion altında dört özgün genişletme betiği yer alır.
- experiments altında S03 veri hazırlama, S04 sürekli ön eğitim, S05 ince ayar, S06 değerlendirme ve GSM8K kuyruk yönetimi bulunur.
- S08–S10 uzun FineMath koşusunu ve ara modelleri kapsar. Bağımsız 10M deneyi ile uzun koşunun 10M noktası farklıdır.
- S11_Recovery250M.py, Dolly ile genel talimat eğitimini ve ardından GSM8K ince ayarını içerir.

Paylaşılan arşivde bulunmayan configs, src/models ve src/utils modüllerini deney kayıtlarından yeniden oluşturdum. Özellikle pertürbasyon katsayısını (0,30) ve model yükleme davranışını özgün Colab yapılandırmasıyla karşılaştırın. GPU eğitimi bu paket üzerinde yeniden çalıştırılmadı. Özgün S12 defteri, ağırlıklar, veri dosyaları ve ara kayıtlar pakette yoktur.

## Eğitim ortamı

Deneylerde Colab, Python 3.13, CUDA 13 ve BF16 kullanıldı. GPU ile uyumlu PyTorch kurduktan sonra depo kökünde çalıştırın.

```bash
python -m pip install -r requirements.txt
python -m experiments.GSM8K --help
```

Bazı deneyler ayrıca flash-linear-attention ve causal-conv1d gerektirir. Eğitim için özgün data klasörü gerekir. GSM8K hazırlama adımı data/evaluation/evaluation_1939.jsonl dosyasının SHA256 değerini doğrular. Dosya eksikse öncelikle Colab projesinden geri getirin. Hash kontrolünü devre dışı bırakmayın. Aşağıdaki kuyruk mevcut CPT kayıtlarını ve hazırlanmış veriyi bekler.

```bash
python -m experiments.GSM8K prepare
python -m experiments.GSM8K post-queue --models M00 M04 M03 --batch-size 16
```

Yalnızca güvendiğiniz eğitim kayıtlarını yükleyin. Ham veri ve ağırlıkların dağıtım koşulları ilgili sağlayıcıya aittir.

## Kaynaklar

[HyperCloning](https://proceedings.mlr.press/v262/samragh24a.html), [Qwen](https://huggingface.co/Qwen/Qwen3.5-0.8B), [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath), [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2), [GSM8K](https://arxiv.org/abs/2110.14168), [Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k).
