# MailCheck • Spam Email Detection

โปรเจกต์ฝึกจำแนกข้อความภาษาอังกฤษด้วย TensorFlow และ LSTM ใช้ได้ทั้งผ่าน Terminal และเว็บ Streamlit

## เริ่มบน Windows

แตก ZIP แล้วเปิดโฟลเดอร์ที่มี app.py ใน VS Code เปิด Terminal แบบ PowerShell ใช้ Python 3.12 แบบ 64 บิต

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

หากคำสั่งแรกหา Python ไม่พบ ให้ตรวจด้วย `py -0p` แล้วติดตั้ง Python 3.12 หากยังไม่มี
เปิด URL ที่ Terminal แสดง ปกติคือ http://localhost:8501 หยุดเว็บด้วย Ctrl+C
บน macOS หรือ Linux สร้าง venv ด้วย python3.12 แล้วใช้ .venv/bin/python แทนพาธของ Windows

## ทดลอง

- ลองกรอก `Win a prize click now` หรือ `Team meeting tomorrow` แล้วกดตรวจอีเมล
- แท็บ CSV รับไฟล์ UTF-8 ที่มีคอลัมน์ text ดาวน์โหลดผลพร้อม prediction และ spam_score ได้
- ลองใช้ data/samples/sample_emails.csv เพื่อตรวจการทำงานแบบกลุ่ม ข้อมูลนี้มีส่วนที่ใช้ฝึกด้วย จึงไม่ควรใช้คะแนนทั้งไฟล์เป็นผลทดสอบ
- ข้อมูลจำลอง 240 แถวสร้างจากการจับคู่ต้นประโยคกับท้ายประโยคแยกตามกลุ่ม รูปแบบซ้ำกันมาก จึงได้คะแนนสูงง่าย โมเดลไม่รู้จักคำทั่วไปจำนวนมาก และอาจเดาผิดแม้ได้คะแนนสูง ห้ามใช้ลบหรือกักอีเมลจริงอัตโนมัติ

## คำสั่งเพิ่มเติมใน PowerShell

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python main.py
& $python -m pytest -q
& $python -m jupyterlab
```

ใช้ทีละคำสั่งหลังตั้งค่า $python โปรแกรม main.py ออกด้วยเมนู 0 เมนู 3 ส่งออกข้อมูลที่ล้างแล้วลง data/processed และเมนู 7 เขียนทับ predictions.csv ในโฟลเดอร์หลัก

## ฝึกกับอีเมลของคุณ

วางไฟล์ UTF-8 ที่ data/raw/Emails.csv โดยมี label และ text ตัวอย่างรูปแบบ

```csv
label,text
ham,"Please review the attached meeting notes"
spam,"Win a prize, click now"
```

รองรับคอลัมน์อื่นเพิ่มเติม ต้องมีอย่างน้อย 10 ข้อความที่แตกต่างกันต่อคลาสหลังล้างข้อมูล ควรใช้ข้อมูลที่หลากหลายกว่านั้นมาก หากข้อความเดียวกันมีสองป้ายกำกับ ให้ตรวจแก้ก่อนฝึก ไม่มีชุดต้นฉบับ 5,171 รายการใน ZIP นี้

หยุดเว็บก่อนฝึก การฝึกแต่ละครั้งเขียนทับ models และ reports สำรองไว้หากต้องการเก็บผลเดิม แล้วเปิดเว็บใหม่หลังฝึกเสร็จ

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.train
& $python -m src.evaluate
```

หากต้องการคืนโมเดลตัวอย่าง ใช้ `& $python -m src.train --demo` การประเมินต้องใช้ CSV ไฟล์เดิมที่เนื้อหาไม่เปลี่ยน รวมถึงรูปแบบขึ้นบรรทัดใหม่

## วิธีทำงาน

1. ลบ Subject ด้านหน้า แยกคำอังกฤษและตัวเลข ตัด stopwords ของ scikit-learn และลดรูปคำด้วย NLTK PorterStemmer ไม่ต้องดาวน์โหลดคลังคำเพิ่มเติม
2. ลบข้อความซ้ำ แบ่ง train/validation/test ประมาณ 70/10/20 โดยรักษาสัดส่วนคลาส แล้วสุ่มลดคลาสที่มีจำนวนมากเฉพาะ train
3. สร้างคลังคำจาก train จำกัด 20,000 รายการ เก็บ 100 คำแรก เติมศูนย์ท้ายข้อความสั้นและใช้ mask
4. Embedding 32 → LSTM 16 → Dropout 0.2 → Dense 32 → Sigmoid ใช้ binary cross-entropy และ Adam สูงสุด 20 epochs ปรับ learning rate และหยุดตาม validation loss
5. คะแนนตั้งแต่ 0.5 จัดเป็น spam ตรวจ precision, recall, F1 และ confusion matrix ใน reports โดยเฉพาะช่อง Ham ที่ถูกทำนายเป็น Spam
6. ไฟล์ models เก็บโมเดล คลังคำ และข้อมูลสำหรับประเมินซ้ำ เก็บไว้เป็นชุดเดียวกัน ผลอาจต่างกันตามเวอร์ชันและฮาร์ดแวร์

ทดสอบเดโมด้วย Python 3.12 และ TensorFlow CPU 2.22.1 บน Linux ใช้โมเดลจากแหล่งที่เชื่อถือได้เท่านั้น
.gitignore ยกเว้นข้อมูลจริง โมเดล และรายงานเพื่อป้องกันการเผยแพร่คำจากอีเมล หากโคลนเฉพาะโค้ดจาก GitHub ให้ฝึก --demo ก่อนเปิดเว็บหรือรันการทดสอบ
