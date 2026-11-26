# تثبيت وتشغيل المشروع على Ubuntu / Linux محلياً

يشرح هذا الملف بالضبط **ماذا يجب تنزيله/تثبيته** على جهاز أوبنتو جديد حتى يعمل التطبيق محلياً بالكامل، بدون مفاتيح API مدفوعة.

المستودع:

```text
https://github.com/maramhd/AI_Cognitive_Partne.git
```

---

## 1) ما يجب تثبيته أو تنزيله

| المطلوب | لماذا تحتاجه | ملاحظة |
|---|---|---|
| `git` | استنساخ المشروع من GitHub | من `apt` |
| Python `3.11` أو `3.12` | تشغيل الكود | أوبنتو 24.04 مناسب مباشرة؛ 22.04 يحتاج تثبيت 3.11 |
| `python3-venv`, `python3-pip` | إنشاء بيئة افتراضية وتثبيت الحزم | من `apt` |
| `curl` | تثبيت Ollama | من `apt` |
| `ffmpeg` | استخراج إطارات الفيديو للاستشهاد بالوقت | من `apt`؛ لا يرفع على GitHub |
| `tesseract-ocr` + لغات `eng`, `rus`, `ara` | قراءة OCR للصور وملفات PDF | من `apt` |
| Ollama | تشغيل النموذج المحلي | من موقع Ollama |
| نموذج `qwen3:1.7b` | المحادثة والتوليد | يُنزّل عبر `ollama pull` |
| نموذج `moondream` | فهم الصور وإطارات الفيديو | يُنزّل عبر `ollama pull` |
| نموذج `intfloat/multilingual-e5-small` | التضمينات الخاصة بـ FAISS | يُنزّل من Hugging Face |
| حزم Python | تشغيل Streamlit والوحدات الأخرى | من `requirements.txt` |

### ما **لا** تحتاج تنزيله من GitHub

لا تنسخ هذه الأشياء من جهاز ويندوز، لأنها خاصة بالجهاز ولا ترفع أصلاً إلى Git:

```text
.venv/
data/
models/ollama/
models/embeddings/
bin/
.env
*.db
*.bin
*.faiss
```

كل ما سبق يُنشأ أو يُنزّل محلياً على جهاز أوبنتو حسب الخطوات أدناه.

---

## 2) تثبيت متطلبات النظام

```bash
sudo apt update
sudo apt install -y git curl python3 python3-venv python3-pip \
  ffmpeg tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus tesseract-ocr-ara
```

تحقق من إصدار Python:

```bash
python3 --version
```

يجب أن يكون `3.11.x` أو `3.12.x`.

إذا كان لديك أوبنتو 22.04 وظهر `3.10`، ثبّت 3.11:

```bash
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-distutils
```

ثم استخدم `python3.11` بدل `python3` في الأوامر التالية.

---

## 3) تثبيت Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

---

## 4) استنساخ المشروع

```bash
git clone https://github.com/maramhd/AI_Cognitive_Partne.git
cd AI_Cognitive_Partne
chmod +x scripts/*.sh
```

---

## 5) تشغيل Ollama وتنزيل نماذج الذكاء

مهم: يجب أن يستخدم أمر `ollama serve` وأمر `ollama pull` **نفس** مسار `OLLAMA_MODELS`، وإلا لن يجد التطبيق النماذج.

### الطرفية الأولى — تشغيل الخادم

```bash
cd AI_Cognitive_Partne
export OLLAMA_MODELS="$PWD/models/ollama"
ollama serve
```

أو بشكل مختصر:

```bash
scripts/start_ollama.sh
```

### الطرفية الثانية — تنزيل النماذج

```bash
cd AI_Cognitive_Partne
export OLLAMA_MODELS="$PWD/models/ollama"

ollama pull qwen3:1.7b
ollama pull moondream
```

`moondream` مطلوب لتحليل الصور المرفقة ولإطارات الفيديو. بدونه سيعمل النص فقط.

---

## 6) تثبيت حزم Python وإنشاء البيئة الافتراضية

```bash
cd AI_Cognitive_Partne
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

الملف `.env` يبقى محلياً ولا يرفع على GitHub.

---

## 7) تنزيل نموذج التضمينات E5

```bash
cd AI_Cognitive_Partne
source .venv/bin/activate

python -m pip install huggingface_hub
huggingface-cli download intfloat/multilingual-e5-small \
  --local-dir "$PWD/models/embeddings/multilingual-e5-small"

export E5_MODEL_DIR="$PWD/models/embeddings/multilingual-e5-small"
```

سكربت `scripts/run_linux.sh` يضبط هذا المتغير تلقائياً عند التشغيل.

---

## 8) تشغيل التطبيق

```bash
scripts/run_linux.sh
```

ثم افتح المتصفح:

```text
http://localhost:8501
```

السكربت يقوم تلقائياً بـ:

1. ضبط `ACP_DATA_DIR`, `MODELS_DIR`, `OLLAMA_MODELS`, `OLLAMA_HOST`, `E5_MODEL_DIR`.
2. إنشاء `.venv` إذا لم يكن موجوداً.
3. تثبيت `requirements.txt`.
4. تشغيل Streamlit على المنفذ `8501`.

---

## 9) حسابات التجربة Demo

```text
demo_teacher   / TeacherDemo2026!
demo_student1  / StudentDemo2026!
demo_student2  / StudentDemo2026!
```

لتهيئة أو إعادة ضبط بيانات التجربة المعزولة:

```bash
source .venv/bin/activate
python scripts/init_demo.py
python scripts/reset_demo.py
```

> `reset_demo.py` يحذف بيانات الـ demo فقط، ولا يمس بيانات الإنتاج.

---

## 10) قاعدة مهمة جداً بخصوص FAISS

لا تنسخ ملف `faiss_index.bin` القديم من جهاز ويندوز إلى جهاز أوبنتو.

الفهرس يجب أن يُستعلام بنفس نموذج التضمين الذي أنشأه. عند جهاز جديد:

- ابدأ بفهرس فارغ.
- ارفع المصادر من واجهة المعلم ليُبنى الفهرس من جديد باستخدام `multilingual-e5-small`.

إذا اضطررت نسخ فهرس قديم، يجب نسخ نموذج E5 نفسه وضبط:

```bash
export E5_MODEL_DIR="$PWD/models/embeddings/multilingual-e5-small"
```

---

## 11) استكشاف الأخطاء الشائعة

| المشكلة | السبب | الحل |
|---|---|---|
| `ollama: command not found` | التثبيت لم يُضف إلى PATH | أعد فتح الطرفية أو سجّل الدخول من جديد |
| النموذج غير موجود | `OLLAMA_MODELS` مختلف بين `serve` و`pull` | استخدم نفس `export` في الطرفيتين |
| OCR لا يقرأ شيئاً | لغات Tesseract غير مثبتة | `tesseract --list-langs` ثم ثبّت اللغة الناقصة |
| الفيديو بدون إطارات | `ffmpeg` غير مثبت | `ffmpeg -version` |
| خطأ embedding compatibility | الفهرس مبني بنموذج آخر | لا تنسخ الفهرس القديم؛ أعد رفع المصادر |
| المنفذ 8501 مشغول | تطبيق آخر يعمل | أوقفه أو غيّر المنفذ في الأمر |

---

## الخلاصة

لجهاز أوبنتو جديد تحتاج فقط:

1. Git + Python 3.11/3.12 + venv/pip.
2. `ffmpeg` و `tesseract-ocr` مع اللغات `eng rus ara`.
3. Ollama + `qwen3:1.7b` + `moondream`.
4. نموذج `intfloat/multilingual-e5-small`.
5. استنساخ المستودع وتشغيل `scripts/run_linux.sh`.

لا تحتاج رفع أو نسخ `.venv`, `data`, `models`, `bin` أو قواعد البيانات إلى GitHub.
