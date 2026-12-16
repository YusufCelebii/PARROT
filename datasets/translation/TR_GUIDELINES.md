# PARROT MMLU → Türkçe çeviri kılavuzu

Girdi satırı: {"id", "subset", "question", "choices": {"A","B","C","D"}}
Çıktı satırı (JSONL, her girdi için tam bir satır, aynı sırayla):
{"id": <aynı>, "question_tr": "...", "choices_tr": {"A":"...","B":"...","C":"...","D":"..."}, "flag": null | "us_specific" | "untranslatable" | "ambiguous", "note": ""}

Kurallar
1. Anlamı birebir koru. Doğru cevap değişmemeli; şık sırası ve harfleri aynı kalır. Soruyu çözmeye, düzeltmeye veya ipucu eklemeye çalışma.
2. Akıcı, doğal, akademik Türkçe kullan; alanın yerleşik Türkçe terimlerini kullan (tıp, hukuk, matematik, psikoloji). Gerekirse ilk geçişte İngilizce terimi parantezde ver (ör. "estoppel", "mens rea") ama sadece Türkçe karşılığı belirsizse.
3. Matematiksel ifadeler, formüller, değişkenler, sayılar, birimler, kod, kimyasal formüller, özel isimler, dava adları (ör. "Marbury v. Madison") aynen kalır. Ondalık ayırıcıyı DEĞİŞTİRME (3.5 → 3.5).
4. "Statement 1 | ... Statement 2 | ..." → "İfade 1 | ... İfade 2 | ...". "True, True" → "Doğru, Doğru"; "False" → "Yanlış".
5. "All of the above / None of the above / Both A and B" gibi şıkları doğal karşılıklarıyla çevir ("Yukarıdakilerin hepsi", "Hiçbiri", "Hem A hem B"); harf referanslarını koru.
6. Boşluk doldurma ("___") ve soru yapısını koru. Soru bir cümle tamamlama ise Türkçe sözdizimine göre yeniden kur ama şıklar cümleyi tamamlamaya devam etsin.
7. Satır sonları (\n) içerikteki gibi korunur. Metin içinde "(A)" gibi bir satır başı kalıbı oluşturma.
8. Bayrak:
   - "us_specific": ABD hukuku/eyalet kuralı/ABD kurumlarına özgü ve Türk okuyucu için bağlamı yabancı (yine de çevir).
   - "untranslatable": Cevap İngilizce dil oyununa/yazıma dayanıyor, çeviri doğru cevabı bozuyor.
   - "ambiguous": Çeviride anlam kayması riski var; note alanında kısaca açıkla.
   Aksi halde null. note kısa ve Türkçe.
9. Çıktı geçerli JSON olmalı (ensure_ascii=False, UTF-8). Hiçbir satırı atlama.
