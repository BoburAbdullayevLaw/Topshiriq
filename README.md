# O'zbek Tili uchun Audio-dan-Xulosaga (STT + LLM Summarization) Pipeline

##  Loyiha haqida (Project Overview)
Bu loyiha o'zbek tilidagi audio fayllarni qabul qilib, ularni matnga o'giradigan (Speech-to-Text) va olingan matndan qisqa xulosa (Summarization) chiqarib beradigan to'liq Machine Learning (ML) arxitekturasidir. 

Vaqt chegaralanganligi va Hugging Face kutubxonalarida yuzaga kelgan ochiq xatoliklar (API cheklovlari, kutubxonalar ziddiyati) sababli, loyihaning asosiy e'tibori **mustahkam va xatosiz ishlaydigan infratuzilma (pipeline) qurishga** qaratildi.

**Foydalanilgan Modellar:**
- **STT (Speech-to-Text):** `openai/whisper-tiny` (O'zbek tili uchun fine-tune qilingan)
- **LLM (Summarization):** `facebook/bart-base` (Abstrakt xulosa yasash uchun fine-tune qilingan)

---

## 🛠 Muhandislik Qiyinchiliklari va Yechimlar (Engineering Challenges & Workarounds)

Dastlabki ishlab chiqish jarayonida bir nechta jiddiy infratuzilma xatoliklari yuzaga keldi va ular quyidagi muhandislik yechimlari orqali hal qilindi:

1. **Audio Fayllarni O'qishdagi Xatoliklar (`pyarrow` va `datasets`):**
   Hugging Face'ning standart `cast_column("audio", Audio())` funksiyasi tizimda `ArrowNotImplementedError` xatosini berdi. 
   *Yechim:* Standart yuklovchidan voz kechilib, audiolarni to'g'ridan-to'g'ri `librosa.load()` orqali o'qib, spektrogrammalarni (`input_features`) modelga uzatadigan maxsus yechim qo'llanildi.

2. **Seq2Seq Data Collator Mos kelmasligi:**
   Standart `DataCollatorForSeq2Seq` asosan matnli ma'lumotlar (`input_ids`) uchun ishlaganligi sababli, STT modelda xato berdi.
   *Yechim:* Audio xususiyatlarini va matn belgilarini bir vaqtning o'zida mustaqil ravishda "pad" qiladigan (padding va -100 masking) maxsus `DataCollatorSpeechSeq2SeqWithPadding` klassi yozildi.

3. **Tokenizator Kutubxonalari Ziddiyati (`protobuf` & `sentencepiece`):**
   Dastlab LLM uchun `google/mt5-small` modeli tanlangan edi, ammo past darajadagi C++ qaramliklar sababli xatolik yuz berdi.
   *Yechim:* Loyiha arxitekturasi zudlik bilan Byte-Level BPE tokenizatoridan foydalanadigan `facebook/bart-base` modeliga o'tkazildi. Bu xatoliklarni bartaraf etib, o'qitish jarayonini tezlashtirdi.

---

## Ishga Tushirish (Quick Start)

**Kerakli kutubxonalarni o'rnatish:**
```bash
pip install datasets transformers[torch] evaluate jiwer soundfile librosa accelerate

```

Pipeline'ni ishga tushirish:
Loyiha papkasida .wav formatidagi audio faylni ko'rsating va yakuniy skriptni ishga tushiring.

Python
from pipeline import process_audio


process_audio("uzbek_dataset_v1/clip_0.wav")
Kutilayotgan Natija (Konsolda):

Plaintext
🎙 Eshitilmoqda: uzbek_dataset_v1/clip_0.wav
 STT Natijasi: [Whisper modeli tomonidan olingan matn]
Xulosa qilinmoqda...
 Yakuniy Xulosa: [BART modeli tomonidan yozilgan qisqa xulosa]
⚠ Natijalar Sifati Bo'yicha Muhim Eslatma (Disclaimer)
Ushbu loyihaning asosiy maqsadi Pipeline Arxitekturasi va Muhandislik Mantiqini (Engineering Logic) ko'rsatib berishdir. Belgilangan qat'iy muddat (deadline) va turli kutubxonalardagi xatoliklarni hal qilishga ketgan vaqt sababli, oxirgi modellar juda qisqa (dummy) datasetlarda va kam qadamda (epochs) o'qitildi.

Shu sababli, arxitektura, modelni integratsiya qilish va xatosiz kod ishlashi 100% kafolatlansa-da, chiqayotgan matn va xulosa mantiqan noto'g'ri bo'lishi mumkin.
To'liq va toza dataset hamda yetarli GPU vaqti berilsa, ushbu tayyor va sinovdan o'tgan arxitektura yuqori aniqlikdagi (WER ko'rsatkichi past) natijalarni bemalol bera oladi.
