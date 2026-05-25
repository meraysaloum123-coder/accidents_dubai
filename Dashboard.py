import streamlit as str
import pandas as pd
import joblib
import numpy as np

# --- 1. إعدادات الصفحة والعنوان ---
str.set_page_config(page_title="نظام تقييم مخاطر القروض", page_icon="🏦", layout="centered")

str.title("🏦 نظام أتمتة وتقييم مخاطر القروض البنكية")
str.write("هذه اللوحة التفاعلية تستخدم نموذج ذكاء اصطناعي (Decision Tree) للتنبؤ بقبول أو رفض طلبات القروض بناءً على ميزات العميل.")

str.markdown("---")

# --- 2. تحميل النموذج والـ Scaler (تمهيداً للمرحلة العاشرة) ---
# ملاحظة: الكود يبحث عن الملفات الجاهزة ليعمل فوراً
try:
    model = joblib.load('best_decision_tree_model.pkl')
    scaler = joblib.load('loan_scaler.pkl')
except:
    str.error("⚠️ تنبيه: لم يتم العثور على ملفات النموذج المدرب (.pkl). تأكدي من تشغيل ملف التدريب الأساسي أولاً لحفظها.")

# --- 3. تصميم واجهة إدخال البيانات للعميل الجديد ---
str.subheader("📊 إدخال بيانات العميل الجديد:")

col1, col2 = str.columns(2)

with col1:
    age = str.slider("العمر (Age)", min_value=18, max_value=70, value=30)
    salary = str.slider("الراتب الشهري بالدولار (Salary)", min_value=1000, max_value=20000, value=5000, step=500)
    work_years = str.slider("سنوات الخبرة (Work Years)", min_value=0, max_value=40, value=5)

with col2:
    debt = str.slider("إجمالي الديون المتراكمة (Debt)", min_value=0, max_value=50000, value=1000, step=500)
    loans_count = str.slider("عدد القروض السابقة النشطة (Loans Count)", min_value=0, max_value=10, value=1)

# --- 4. معالجة البيانات والتنبؤ عند الضغط على الزر ---
str.markdown("---")

if str.button("🚀 تحليل مخاطر الطلب واتخاذ القرار"):
    
    # تحويل المدخلات إلى DataFrame متناسق مع النموذج
    input_data = pd.DataFrame({
        'age': [age],
        'salary': [salary],
        'debt': [debt],
        'work_years': [work_years],
        'loans_count': [loans_count]
    })
    
    # تطبيق الـ Scaling
    input_scaled = scaler.transform(input_data)
    
    # التنبؤ
    prediction = model.predict(input_scaled)
    
    # عرض النتيجة للمستخدم بشكل مرئي وثري
    str.subheader("🎯 القرار الذكي للنموذج:")
    
    if prediction[0] == 1:
        str.success("✅ **Loan Approved (تم قبول طلب القرض)**")
        str.balloons() # تأثير احتفالي عند القبول
        str.info(f"التحليل الإحصائي: الراتب الحالي ({salary}$) يقع ضمن نطاق الملاءة المالية الآمنة للبنك.")
    else:
        str.error("❌ **Loan Rejected (تم رفض طلب القرض)**")
        str.warning("التحليل الإحصائي: الطلب يحمل تصنيف 'مخاطر عالية'، نظراً لعدم كفاية الدخل لتغطية العبء الائتماني وفقاً لقواعد شجرة القرار.")