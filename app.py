import os
import time
os.environ["PYTHONIOENCODING"] = "utf-8"

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from google import genai
from google.genai import types

st.set_page_config(page_title="المستشار العقاري الذكي - مصر", page_icon="🏢", layout="wide")

@st.cache_resource
def load_bundle():
    return joblib.load("real_estate_pricing_bundle.joblib")

@st.cache_data
def load_data():
    return pd.read_csv("egypt_real_estate_clean.csv")

bundle = load_bundle()
df = load_data()

def clean_level_col(val):
    val_str = str(val).strip().lower()
    if val_str in ['ground', '0', 'أرضي']:
        return 0
    try:
        return int(float(val_str))
    except:
        return -1

# 1. دالة تقييم الصفقات (Valuation Engine)
def evaluate_deal(property_input, asking_price=None):
    row = pd.DataFrame([property_input])
    row['Is_Villa'] = 1 if property_input['Type'] in ['Standalone Villa', 'Twin House', 'Town House'] else 0
    row['Avg_Room_Area'] = property_input['Area'] / max(property_input['Bedrooms'], 1)
    row['Bath_to_Bed_Ratio'] = property_input['Bathrooms'] / max(property_input['Bedrooms'], 1)
    
    comp_name = property_input.get('Compound', 'Unknown')
    city_name = property_input['City'] if property_input['City'] in bundle['known_cities'] else 'Other'
    
    row['Is_Compound'] = 0 if comp_name in ['Unknown', 'Not In Compound', 'Not in Compound'] else 1
    row['Compound_Market_PPS'] = bundle['comp_pps_map'].get(comp_name, bundle['global_median_pps'])
    row['City_Market_PPS'] = bundle['city_pps_map'].get(city_name, bundle['global_median_pps'])
    row['City_Grouped'] = city_name
    
    cat_cols = ['Type', 'Furnished', 'Payment_Option', 'Delivery_Status', 'City_Grouped']
    row_enc = pd.get_dummies(row, columns=cat_cols, dtype=int)
    row_aligned = row_enc.reindex(columns=bundle['feature_columns'], fill_value=0).astype(float)
    
    pred_xgb = float(np.expm1(bundle['xgb_model'].predict(row_aligned)[0]))
    pred_rf = float(np.expm1(bundle['rf_model'].predict(row_aligned)[0]))
    
    w_xgb = bundle['ensemble_weights']['xgb']
    w_rf = bundle['ensemble_weights']['rf']
    pred_egp = (w_xgb * pred_xgb) + (w_rf * pred_rf)
    
    fair_min, fair_max = pred_egp * 0.90, pred_egp * 1.10
    
    result = {
        "estimated_fair_price": round(pred_egp, -3),
        "xgb_prediction": round(pred_xgb, -3),
        "rf_prediction": round(pred_rf, -3),
        "fair_range": (round(fair_min, -3), round(fair_max, -3)),
        "estimated_price_per_sqm": round(pred_egp / property_input['Area'], 0)
    }
    
    if asking_price and asking_price > 0:
        diff_pct = ((asking_price - pred_egp) / pred_egp) * 100
        if diff_pct < -10:
            verdict = "Great Deal (فرصة ممتازة - أقل من سعر السوق)"
        elif diff_pct <= 10:
            verdict = "Fair Price (سعر عادل ومناسب للسوق)"
        else:
            verdict = "Overpriced (مبالغ في سعره مقارنة بالسوق)"
        result["asking_price"] = asking_price
        result["difference_pct"] = f"{diff_pct:+.1f}%"
        result["verdict"] = verdict
        
    return result

# 2. دالة نظام الترشيحات الذكي (Smart Recommendation Engine)
def recommend_properties(budget_egp, preferred_type="Apartment", min_bedrooms=2, min_area=100, payment_preference="Any", top_n=5):
    max_budget = budget_egp * 1.10
    min_budget = budget_egp * 0.60
    
    candidates = df[
        (df['Price'] >= min_budget) &
        (df['Price'] <= max_budget) &
        (df['Type'] == preferred_type) &
        (df['Bedrooms'] >= min_bedrooms) &
        (df['Area'] >= min_area)
    ].copy()
    
    if payment_preference != "Any":
        candidates = candidates[candidates['Payment_Option'] == payment_preference]
        
    if len(candidates) == 0:
        return pd.DataFrame(), pd.DataFrame()

    candidates['Budget_Diff_Pct'] = np.abs(candidates['Price'] - budget_egp) / budget_egp
    candidates = candidates.sort_values(by='Budget_Diff_Pct').head(150).copy()
    
    feat_df = candidates.copy()
    feat_df['Level'] = feat_df['Level'].apply(clean_level_col).astype(int)
    feat_df['Is_Villa'] = (feat_df['Type'].isin(['Standalone Villa', 'Twin House', 'Town House'])).astype(int)
    feat_df['Avg_Room_Area'] = feat_df['Area'] / feat_df['Bedrooms'].clip(lower=1)
    feat_df['Bath_to_Bed_Ratio'] = feat_df['Bathrooms'] / feat_df['Bedrooms'].clip(lower=1)
    feat_df['Is_Compound'] = (~feat_df['Compound'].isin(['Unknown', 'Not In Compound', 'Not in Compound'])).astype(int)
    feat_df['Compound_Market_PPS'] = feat_df['Compound'].map(bundle['comp_pps_map']).fillna(bundle['global_median_pps'])
    feat_df['City_Market_PPS'] = feat_df['City_Grouped'].map(bundle['city_pps_map']).fillna(bundle['global_median_pps'])
    
    cat_cols = ['Type', 'Furnished', 'Payment_Option', 'Delivery_Status', 'City_Grouped']
    feat_enc = pd.get_dummies(feat_df, columns=cat_cols, dtype=int)
    feat_aligned = feat_enc.reindex(columns=bundle['feature_columns'], fill_value=0).astype(float)
    
    pred_xgb = np.expm1(bundle['xgb_model'].predict(feat_aligned))
    pred_rf = np.expm1(bundle['rf_model'].predict(feat_aligned))
    candidates['Fair_Value_EGP'] = np.round((bundle['ensemble_weights']['xgb'] * pred_xgb) + (bundle['ensemble_weights']['rf'] * pred_rf), -3)
    candidates['Deal_Saving_Pct'] = np.round(((candidates['Fair_Value_EGP'] - candidates['Price']) / candidates['Fair_Value_EGP']) * 100, 1)
    
    budget_score = np.clip(1 - candidates['Budget_Diff_Pct'], 0, 1) * 40
    area_score = np.clip(candidates['Area'] / candidates['Area'].max(), 0, 1) * 30
    deal_score = np.clip((candidates['Deal_Saving_Pct'] + 20) / 40, 0, 1) * 30
    candidates['Match_Score'] = np.round(budget_score + area_score + deal_score, 1)
    
    valid_locs = candidates[(candidates['City_Grouped'] != 'Other') & (~candidates['Compound'].isin(['Unknown', 'Not In Compound', 'Not in Compound']))]
    if len(valid_locs) == 0:
        valid_locs = candidates[candidates['City_Grouped'] != 'Other']
        
    top_locations = (
        valid_locs.groupby(['City_Grouped', 'Compound'])
        .agg(
            Available_Units=('Price', 'count'),
            Median_Price=('Price', 'median'),
            Median_Area=('Area', 'median'),
            Avg_Match_Score=('Match_Score', 'mean')
        )
        .reset_index()
        .sort_values(by=['Avg_Match_Score', 'Available_Units'], ascending=False)
        .head(5)
    )
    top_locations['Avg_Match_Score'] = top_locations['Avg_Match_Score'].round(1)
    
    top_units = candidates.sort_values(by='Match_Score', ascending=False).head(top_n)[
        ['City_Grouped', 'Compound', 'Type', 'Area', 'Bedrooms', 'Bathrooms', 'Payment_Option', 'Price', 'Fair_Value_EGP', 'Deal_Saving_Pct', 'Match_Score']
    ]
    return top_locations, top_units

# جلب المفتاح سرياً من إعدادات Streamlit Cloud بدون إظهار خانة للمستخدم
api_key = st.secrets.get("GEMINI_API_KEY", "").strip() if "GEMINI_API_KEY" in st.secrets else ""

# القائمة الجانبية (نظيفة بدون خانة API Key)
with st.sidebar:
    st.title("🏢 SEDA Real Estate AI")
    st.markdown("**مشروع التخرج - مبادرة رواد مصر الرقمية (DEPI)**")
    st.divider()
    st.info("محرك هجين: XGBoost + Random Forest + Recommendation Engine + Gemini AI")

st.title("🇪🇬 منصة التسعير والترشيحات والاستشارات العقارية الذكية")
tab1, tab2, tab3, tab4 = st.tabs([
    "💬 1. المستشار الذكي (AI Chat)",
    "🎯 2. نظام الترشيحات (Recommender)",
    "🧮 3. حاسبة التسعير الفورية",
    "📊 4. مؤشرات السوق (Dashboard)"
])

# ================= التبويب 1: الشات الذكي مع أداتي التسعير والترشيح =================
with tab1:
    st.subheader("تحدث مع المستشار العقاري الذكي بالعامية المصرية")
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "أهلاً بيك! تقدر تسألني عن السعر العادل لأي شقة أو فيلا، أو تقولي ميزانيتك كام وأنا أرشحلك أفضل المناطق والفرص في مصر."}
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("مثال: معايا 4.5 مليون عايز شقة 3 أوض، أشتري فين؟ أو قيّملي شقة في ميفيدا..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        if not api_key:
            st.error("⚠️ لم يتم ضبط مفتاح GEMINI_API_KEY في إعدادات Streamlit Secrets.")
        else:
            with st.chat_message("assistant"):
                with st.spinner("جاري التحليل والبحث في السوق..."):
                    client = genai.Client(api_key=api_key)
                    
                    def appraise_egypt_property(
                        property_type: str, area_sqm: float, bedrooms: int, bathrooms: int, city: str,
                        compound: str = "Unknown", level: int = 2, furnished: str = "No",
                        payment_option: str = "Cash", delivery_status: str = "Immediate",
                        finishing_score: int = 3, asking_price: float = None
                    ) -> dict:
                        """تقييم السعر العادل لعقار محدد في مصر ومقارنته بالسعر المطلوب.
                        Args:
                            property_type: Apartment, Standalone Villa, Twin House, Town House, Duplex, Penthouse, Chalet, Studio
                            area_sqm: المساحة بالمتر المربع
                            bedrooms: عدد غرف النوم
                            bathrooms: عدد الحمامات
                            city: المنطقة بالإنجليزية مثل: New Cairo - El Tagamoa, Sheikh Zayed, 6Th Of October, Madinaty, Rehab City, North Coast, Ain Sukhna, Maadi, Nasr City, Heliopolis, New Capital City, Shorouk City, Mostakbal City, Obour City, Other
                            compound: اسم الكمبوند بالإنجليزية مثل Mivida, Madinaty, Palm Hills أو Unknown
                            level: رقم الدور (0 للأرضي)
                            furnished: Yes أو No
                            payment_option: Cash أو Installment
                            delivery_status: Immediate أو Under_Construction
                            finishing_score: درجة التشطيب: -1 لغير محدد (Unknown)، 0 بدون تشطيب (Not Finished)، 1 طوب أحمر/محارة (Core & Shell)، 2 نصف تشطيب (Semi-Finished)، 3 متشطب بالكامل (Finished)
                            asking_price: السعر المطلوب بالجنيه المصري
                        """
                        prop_dict = {
                            'Type': property_type, 'Bedrooms': bedrooms, 'Bathrooms': bathrooms,
                            'Area': area_sqm, 'Level': level, 'Furnished': furnished,
                            'Payment_Option': payment_option, 'Delivery_Status': delivery_status,
                            'Finishing_Score': finishing_score, 'City': city, 'Compound': compound
                        }
                        return evaluate_deal(prop_dict, asking_price=asking_price)

                    def recommend_by_budget(
                        budget_egp: float, preferred_type: str = "Apartment",
                        min_bedrooms: int = 2, min_area: float = 100
                    ) -> dict:
                        """ترشيح أفضل المناطق والوحدات العقارية في مصر بناءً على ميزانية العميل ومواصفاته.
                        Args:
                            budget_egp: ميزانية العميل بالجنيه المصري
                            preferred_type: Apartment, Standalone Villa, Twin House, Town House, Duplex, Penthouse, Chalet, Studio
                            min_bedrooms: الحد الأدنى لعدد الغرف
                            min_area: الحد الأدنى للمساحة بالمتر
                        """
                        locs, units = recommend_properties(budget_egp, preferred_type, min_bedrooms, min_area, top_n=3)
                        if locs.empty:
                            return {"message": "لم يتم العثور على وحدات مطابقة تماماً لهذه الميزانية."}
                        return {
                            "top_locations": locs.to_dict(orient="records"),
                            "top_deals": units[['City_Grouped', 'Compound', 'Area', 'Bedrooms', 'Price', 'Fair_Value_EGP', 'Deal_Saving_Pct']].to_dict(orient="records")
                        }

                    sys_inst = """أنت مستشار عقاري مصري ذكي. إذا سأل المستخدم عن تقييم عقار محدد استدعِ `appraise_egypt_property`، وإذا ذكر ميزانيته وطلب ترشيحات لأفضل الأماكن أو الفرص استدعِ `recommend_by_budget`. تأكد من تمرير finishing_score بالقيم الصحيحة (-1 غير محدد، 0 بدون تشطيب، 1 طوب أحمر، 2 نصف تشطيب، 3 متشطب بالكامل). لا تخمن أي أرقام من عندك واشرح النتيجة بالمصري البسيط."""
                    
                    models_to_try = [
                        "gemini-3.5-flash-lite",
                        "gemini-3.5-flash-lite",
                        "gemini-3.5-flash-lite",
                        "gemini-3.5-flash",
                        "gemini-2.5-flash-lite"
                    ]
                    success = False
                    for model_name in models_to_try:
                        try:
                            chat = client.chats.create(
                                model=model_name,
                                config=types.GenerateContentConfig(
                                    system_instruction=sys_inst,
                                    tools=[appraise_egypt_property, recommend_by_budget],
                                    temperature=0.2
                                )
                            )
                            response = chat.send_message(prompt)
                            reply = response.text
                            st.markdown(reply)
                            st.session_state.messages.append({"role": "assistant", "content": reply})
                            success = True
                            break
                        except Exception as e:
                            err_msg = str(e)
                            if any(code in err_msg for code in ["503", "UNAVAILABLE", "404", "NOT_FOUND", "429"]):
                                time.sleep(2)
                            else:
                                st.error(f"حدث خطأ في الاتصال: {repr(e)}")
                                success = True
                                break
                    if not success:
                        st.warning("السيرفرات عليها ضغط حالياً، برجاء المحاولة مرة أخرى بعد ثوانٍ.")

# ================= التبويب 2: نظام الترشيحات الذكي =================
with tab2:
    st.subheader("🎯 اكتشف أفضل المناطق والصفقات المناسبة لميزانيتك")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        rec_budget = st.number_input("ميزانيتك المتاحة (بالجنيه)", min_value=500000, max_value=100000000, value=4500000, step=250000)
    with r2:
        rec_type = st.selectbox("نوع الوحدة المطلوب", ['Apartment', 'Standalone Villa', 'Twin House', 'Town House', 'Duplex', 'Penthouse', 'Chalet', 'Studio'], key="rec_type")
    with r3:
        rec_beds = st.number_input("الحد الأدنى للغرف", min_value=1, max_value=10, value=3, key="rec_beds")
    with r4:
        rec_area = st.number_input("الحد الأدنى للمساحة (م²)", min_value=40, max_value=1500, value=130, key="rec_area")

    if st.button("🚀 رشّح لي أفضل المناطق والوحدات", type="primary"):
        locs, units = recommend_properties(rec_budget, rec_type, rec_beds, rec_area)
        if locs.empty:
            st.warning("لم نجد وحدات مطابقة تماماً لهذه الميزانية، جرب زيادة الميزانية قليلاً أو تقليل المساحة.")
        else:
            st.markdown("### 📍 أفضل 5 مناطق وكمبوندات تناسب ميزانيتك")
            st.dataframe(locs, use_container_width=True, hide_index=True)
            st.markdown("### 🏆 أفضل 5 وحدات عقارية (أعلى قيمة مقابل سعر بناءً على توقع الذكاء الاصطناعي)")
            st.dataframe(units, use_container_width=True, hide_index=True)

# ================= التبويب 3: الحاسبة اليدوية المباشرة =================
FINISHING_MAP = {
    "متشطب بالكامل (Finished)": 3,
    "نصف تشطيب (Semi-Finished)": 2,
    "طوب أحمر / محارة (Core & Shell)": 1,
    "بدون تشطيب (Not Finished)": 0,
    "غير محدد (Unknown)": -1
}

with tab3:
    st.subheader("احسب السعر العادل مباشرة من الموديل")
    col1, col2, col3 = st.columns(3)
    with col1:
        p_type = st.selectbox("نوع العقار", ['Apartment', 'Standalone Villa', 'Twin House', 'Town House', 'Duplex', 'Penthouse', 'Chalet', 'Studio'])
        city = st.selectbox("المنطقة / المدينة", sorted(bundle['known_cities']))
        compound = st.text_input("اسم الكمبوند (اختياري بالإنجليزية مثل Mivida)", value="Mivida")
        finishing = st.selectbox("مستوى التشطيب", list(FINISHING_MAP.keys()))
    with col2:
        area = st.number_input("المساحة (متر مربع)", min_value=30, max_value=2000, value=180)
        bedrooms = st.number_input("عدد غرف النوم", min_value=1, max_value=12, value=3)
        bathrooms = st.number_input("عدد الحمامات", min_value=1, max_value=10, value=3)
        level = st.number_input("الدور (0 للأرضي)", min_value=0, max_value=20, value=2)
    with col3:
        furnished = st.selectbox("حالة الفرش", ['No', 'Yes'])
        payment = st.selectbox("طريقة الدفع", ['Cash', 'Installment'])
        delivery = st.selectbox("موعد الاستلام", ['Immediate', 'Under_Construction'])
        asking = st.number_input("السعر المطلوب من البائع (اختياري - بالجنيه)", min_value=0, value=8500000, step=100000)

    if st.button("احسب السعر العادل وقيّم الصفقة", type="primary"):
        inp = {
            'Type': p_type, 'Bedrooms': bedrooms, 'Bathrooms': bathrooms, 'Area': area,
            'Level': level, 'Furnished': furnished, 'Payment_Option': payment,
            'Delivery_Status': delivery, 'Finishing_Score': FINISHING_MAP[finishing], 'City': city,
            'Compound': compound if compound.strip() else 'Unknown'
        }
        res = evaluate_deal(inp, asking_price=asking if asking > 0 else None)
        m1, m2, m3 = st.columns(3)
        m1.metric("السعر العادل المقدر", f"{res['estimated_fair_price']:,.0f} EGP")
        m2.metric("سعر المتر العادل", f"{res['estimated_price_per_sqm']:,.0f} EGP/m²")
        m3.metric("النطاق السعري العادل", f"{res['fair_range'][0]/1e6:.2f}M - {res['fair_range'][1]/1e6:.2f}M")
        if "verdict" in res:
            st.info(f"**تقييم الصفقة ({res['difference_pct']}):** {res['verdict']}")

# ================= التبويب 4: مؤشرات السوق =================
with tab4:
    st.subheader(f"نظرة عامة على بيانات السوق المصري ({len(df):,} عقار)")
    k1, k2, k3 = st.columns(3)
    k1.metric("إجمالي العقارات المحللة", f"{len(df):,}")
    k2.metric("وسيط السعر في السوق", f"{df['Price'].median():,.0f} EGP")
    k3.metric("وسيط سعر المتر", f"{df['Price_Per_Sqm'].median():,.0f} EGP/m²")
    top_cities = df.groupby('City_Grouped')['Price_Per_Sqm'].median().sort_values(ascending=False).head(10).reset_index()
    fig = px.bar(top_cities, x='Price_Per_Sqm', y='City_Grouped', orientation='h',
                 title="أعلى 10 مناطق في متوسط سعر المتر (جنيه)",
                 labels={'Price_Per_Sqm': 'وسيط سعر المتر (EGP)', 'City_Grouped': 'المنطقة'})
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)
