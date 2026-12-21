from datetime import datetime, timezone, date, time
import json
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from db import (init_db, add_batch, add_reading, add_quality, batches_df,
                readings_df, quality_df, save_calibration)
from shelf_life import build_batch_features, train_model, predict_total_days, FEATURES

st.set_page_config(page_title="AgroTrack Apple", page_icon="🍎", layout="wide")
init_db()

st.title("🍎 AgroTrack Apple")
st.caption("Starking elması | Normal soğuk hava deposu | İzlenebilirlik ve deneysel raf ömrü araştırması")
st.info("Bu prototip araştırma ve kayıt amaçlıdır. Raf ömrü tahmini, yeterli parti verisiyle kalibre edilmeden gösterilmez; gıda güvenliği veya tüketilebilirlik kararı vermez.")

batches = batches_df()
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Parti oluştur", "Sıcaklık / nem", "Kalite ölçümü", "Raf ömrü analizi", "Verileri dışa aktar"
])

with tab1:
    st.subheader("Yeni Starking elma partisi")
    with st.form("batch_form"):
        c1, c2 = st.columns(2)
        code = c1.text_input("Parti kodu", placeholder="STK-2026-001")
        harvest_day = c2.date_input("Hasat tarihi", value=date.today())
        harvest_time = c2.time_input("Hasat saati", value=datetime.now().time().replace(second=0, microsecond=0))
        harvest = datetime.combine(harvest_day, harvest_time)
        orchard = c1.text_input("Bahçe / üretici kodu")
        maturity = c2.number_input("Olgunluk indeksi (ölçüm yönteminizi not edin)", min_value=0.0, value=0.0, step=0.1)
        firmness = c1.number_input("Başlangıç sertliği (ölçüm birimini belirtin)", min_value=0.0, value=0.0, step=0.1)
        weight = c2.number_input("Örnek başlangıç ağırlığı (g)", min_value=0.0, value=0.0, step=1.0)
        packaging = st.text_input("Ambalaj / kasa bilgisi")
        notes = st.text_area("Notlar")
        submitted = st.form_submit_button("Partiyi kaydet")
        if submitted:
            if not code.strip():
                st.error("Parti kodu zorunludur.")
            else:
                try:
                    add_batch({
                        "batch_code": code.strip(), "variety": "Starking",
                        "harvest_at": harvest.isoformat(), "orchard": orchard,
                        "maturity_index": maturity or None,
                        "initial_firmness": firmness or None,
                        "initial_weight_g": weight or None,
                        "packaging": packaging, "notes": notes
                    })
                    st.success("Parti kaydedildi.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Kayıt yapılamadı: {e}")

with tab2:
    st.subheader("Sıcaklık ve bağıl nem kaydı")
    if batches.empty:
        st.warning("Önce bir parti oluşturun.")
    else:
        options = {f"{r.batch_code} (ID: {r.id})": int(r.id) for _, r in batches.iterrows()}
        selected = st.selectbox("Parti", list(options.keys()), key="reading_batch")
        with st.form("reading_form"):
            c1, c2, c3 = st.columns(3)
            recorded_day = c1.date_input("Ölçüm tarihi", value=date.today(), key="rd")
            recorded_time = c1.time_input("Ölçüm saati", value=datetime.now().time().replace(second=0, microsecond=0), key="rt")
            recorded = datetime.combine(recorded_day, recorded_time)
            temp = c2.number_input("Sıcaklık (°C)", min_value=-30.0, max_value=60.0, value=3.0, step=0.1)
            rh = c3.number_input("Bağıl nem (%)", min_value=0.0, max_value=100.0, value=90.0, step=1.0)
            stage = st.selectbox("Aşama", ["Soğuk hava deposu", "Paketleme", "Nakliye", "Market"])
            location = st.text_input("Konum / tesis")
            source = st.selectbox("Veri kaynağı", ["manual", "sensor", "csv_import"])
            sensor_id = st.text_input("Sensör kimliği (varsa)")
            ok = st.form_submit_button("Ölçümü kaydet")
            if ok:
                add_reading({
                    "batch_id": options[selected], "recorded_at": recorded.isoformat(),
                    "stage": stage, "temperature_c": temp,
                    "relative_humidity_pct": rh, "location": location,
                    "source": source, "sensor_id": sensor_id
                })
                st.success("Ölçüm kaydedildi.")
                st.rerun()
        rid = options[selected]
        rdf = readings_df(rid)
        if not rdf.empty:
            st.dataframe(rdf, use_container_width=True, hide_index=True)
            st.plotly_chart(px.line(rdf, x="recorded_at", y="temperature_c",
                                    color="stage", markers=True,
                                    title="Sıcaklık geçmişi (°C)"), use_container_width=True)
            rhdf = rdf.dropna(subset=["relative_humidity_pct"])
            if not rhdf.empty:
                st.plotly_chart(px.line(rhdf, x="recorded_at", y="relative_humidity_pct",
                                        color="stage", markers=True,
                                        title="Bağıl nem geçmişi (%)"), use_container_width=True)
        else:
            st.caption("Bu parti için henüz ölçüm yok.")

with tab3:
    st.subheader("Periyodik kalite değerlendirmesi")
    if batches.empty:
        st.warning("Önce bir parti oluşturun.")
    else:
        options = {f"{r.batch_code} (ID: {r.id})": int(r.id) for _, r in batches.iterrows()}
        selected = st.selectbox("Parti", list(options.keys()), key="quality_batch")
        with st.form("quality_form"):
            checked_day = st.date_input("Kontrol tarihi", value=date.today(), key="qd")
            checked_time = st.time_input("Kontrol saati", value=datetime.now().time().replace(second=0, microsecond=0), key="qt")
            checked = datetime.combine(checked_day, checked_time)
            c1, c2, c3 = st.columns(3)
            firm = c1.number_input("Sertlik", min_value=0.0, value=0.0, step=0.1)
            wgt = c2.number_input("Ağırlık (g)", min_value=0.0, value=0.0, step=1.0)
            color = c3.number_input("Renk skoru (protokolünüzü tanımlayın)", min_value=0.0, value=0.0, step=0.1)
            c4, c5 = st.columns(2)
            decay = c4.number_input("Çürüme oranı (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.5)
            visual = c5.number_input("Görsel kalite skoru (ölçeğinizi tanımlayın)", min_value=0.0, value=0.0, step=0.1)
            qnotes = st.text_area("Kontrol yöntemi / not")
            qok = st.form_submit_button("Kalite ölçümünü kaydet")
            if qok:
                add_quality({
                    "batch_id": options[selected], "checked_at": checked.isoformat(),
                    "firmness": firm or None, "weight_g": wgt or None,
                    "color_score": color or None, "decay_pct": decay,
                    "visual_score": visual or None, "notes": qnotes
                })
                st.success("Kalite ölçümü kaydedildi.")
                st.rerun()
        qdf = quality_df(options[selected])
        if not qdf.empty:
            st.dataframe(qdf, use_container_width=True, hide_index=True)
            if qdf.firmness.notna().any():
                st.plotly_chart(px.line(qdf, x="checked_at", y="firmness",
                                        markers=True, title="Sertlik değişimi"), use_container_width=True)
            st.plotly_chart(px.line(qdf, x="checked_at", y="decay_pct",
                                    markers=True, title="Çürüme oranı değişimi (%)"), use_container_width=True)

with tab4:
    st.subheader("Deneysel kalan raf ömrü modeli")
    st.markdown("""
    Model, önceden tanımlanmış kalite endpoint'ine (bu prototipte çürüme oranı eşiği) ulaşana kadar
    yapılan periyodik kalite kontrollerini kullanır. Her kontrol anında yalnızca o ana kadar toplanan
    sıcaklık/nem verileri modele verilir; hedef, endpoint'e kalan gündür.
    """)
    st.warning("Çürüme oranı eşiği araştırma protokolünde önceden belirlenmelidir. Bu eşik gıda güvenliği veya tüketilebilirlik ölçütü değildir.")
    if batches.empty:
        st.warning("Analiz için önce parti, çevresel ölçüm ve kalite kaydı oluşturun.")
    else:
        decay_limit = st.number_input("Araştırma endpoint'i: çürüme oranı eşiği (%)", min_value=0.1, max_value=100.0, value=5.0, step=0.5)
        all_r = readings_df()
        all_q = quality_df()
        from shelf_life import build_landmark_dataset, current_batch_features
        train_df = build_landmark_dataset(batches, all_r, all_q, decay_limit)
        n_batches = train_df.batch_id.nunique() if not train_df.empty else 0
        st.write(f"Endpoint'e ulaşmış ve öncesinde kalite kontrolü bulunan bağımsız parti: **{n_batches}**")
        if not train_df.empty:
            st.dataframe(train_df, use_container_width=True, hide_index=True)
        st.caption("Endpoint'e henüz ulaşmayan partiler sağdan sansürlüdür; bu temel prototipte eğitim etiketine dönüştürülmez.")
        if st.button("Modeli parti bazında çapraz doğrula ve kalibre et", disabled=n_batches < 8):
            try:
                model, mae, r2, n = train_model(train_df)
                st.session_state["apple_model"] = model
                st.session_state["apple_model_mae"] = mae
                st.session_state["apple_model_r2"] = r2
                st.success(f"Model kalibre edildi. Bağımsız parti sayısı: {n}")
            except Exception as e:
                st.error(str(e))
        if n_batches < 8:
            st.info("Model tahminini etkinleştirmek için en az 8 bağımsız partide endpoint'e ulaşan kalite verisi ve endpoint öncesi ölçümler gerekir. Daha fazla parti ve farklı hasat dönemleri daha güvenilir değerlendirme sağlar.")
        if "apple_model" in st.session_state:
            st.metric("Parti bazlı çapraz doğrulama MAE", f"{st.session_state['apple_model_mae']:.1f} gün")
            r2v = st.session_state["apple_model_r2"]
            st.metric("Çapraz doğrulama R²", f"{r2v:.2f}" if np.isfinite(r2v) else "Hesaplanamadı")
            choices = {f"{r.batch_code} (ID: {r.id})": int(r.id) for _, r in batches.iterrows()}
            selected = st.selectbox("Kalan süre tahmini yapılacak parti", list(choices.keys()))
            bid = choices[selected]
            b = batches[batches.id == bid].iloc[0]
            rr = all_r[all_r.batch_id == bid]
            feat = current_batch_features(b, rr)
            if feat is None:
                st.warning("Bu parti için geçerli sıcaklık kaydı bulunamadı.")
            else:
                remaining = predict_total_days(st.session_state["apple_model"], feat)
                st.metric("Modelin tahmin ettiği kalan süre", f"{remaining:.1f} gün")
                st.caption("Bu çıktı, deneysel kalite endpoint'ine kalan süre tahminidir; ticari raf ömrü garantisi veya güvenli tüketim kararı değildir. Model yalnızca eğitim verisinin temsil ettiği koşullarda anlamlıdır.")

with tab5:
    st.subheader("Verileri CSV olarak indir")
    bdf = batches_df()
    rdf = readings_df()
    qdf = quality_df()
    for label, df, filename in [
        ("Partiler", bdf, "apple_batches.csv"),
        ("Çevresel ölçümler", rdf, "apple_readings.csv"),
        ("Kalite ölçümleri", qdf, "apple_quality_checks.csv")
    ]:
        st.markdown(f"**{label}**")
        st.download_button(f"{label} CSV indir", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=filename, mime="text/csv")
        st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()
st.caption("AgroTrack Apple prototipi • Ölçüm cihazları ve kalite protokolü doğrulanmadan sonuçlar ticari/gıda güvenliği kararı olarak kullanılmamalıdır.")
