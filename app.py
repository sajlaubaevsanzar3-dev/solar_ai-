"""
AI Solar Energy — күн электр станциясының өнімін болжау жүйесі
Іске қосу:  pip install streamlit scikit-learn pandas numpy
            streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="AI Solar Energy", page_icon="☀️", layout="wide")

FEATURES = ["Радиация (Вт/м²)", "Температура (°C)", "Бұлттылық (%)",
            "Жел (м/с)", "Панель ауданы (м²)", "ПӘК (%)", "Көлбеу бұрыш (°)"]


# ---------- 1. Деректер (физикалық модель + шу) ----------
def physical_power(rad, temp, cloud, wind, area, eff, tilt):
    """Қуат (кВт): P = G*A*η*(1 - 0.004*(Tpanel-25)) * бұлт * көлбеу"""
    t_panel = temp + rad / 800 * 25 - wind * 0.8        # панель температурасы
    temp_loss = 1 - 0.004 * (t_panel - 25)
    cloud_f = 1 - 0.75 * (cloud / 100) ** 1.3
    tilt_f = 1 - ((tilt - 35) / 90) ** 2 * 0.25          # оңтайлы ~35°
    return np.maximum(rad * area * eff / 100 * temp_loss * cloud_f * tilt_f / 1000, 0)


def make_data(n, seed):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({
        FEATURES[0]: r.uniform(0, 1000, n),
        FEATURES[1]: r.uniform(-20, 40, n),
        FEATURES[2]: r.uniform(0, 100, n),
        FEATURES[3]: r.uniform(0, 15, n),
        FEATURES[4]: r.uniform(5, 100, n),
        FEATURES[5]: r.uniform(15, 23, n),
        FEATURES[6]: r.uniform(0, 60, n),
    })
    y = physical_power(*[X[c] for c in FEATURES])
    y = y * r.normal(1, 0.04, n)                         # өлшеу шуы
    return X, np.maximum(y, 0)


@st.cache_resource
def train():
    X, y = make_data(6000, seed=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    model = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    p = model.predict(Xte)
    Xn, yn = make_data(1000, seed=99)                    # мүлдем жаңа деректер
    pn = model.predict(Xn)
    m = {"mae": mean_absolute_error(yte, p), "r2": r2_score(yte, p),
         "mae_new": mean_absolute_error(yn, pn), "r2_new": r2_score(yn, pn)}
    return model, m


model, metrics = train()

# ---------- 2. Интерфейс ----------
st.title("☀️ AI Solar Energy")
st.caption("Күн панельдерінің өндіретін қуатын жасанды интеллект арқылы болжау")

tab1, tab2, tab3 = st.tabs(["🔮 Болжам", "📊 Модель және тест", "⚠️ Шектеулер"])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Параметрлерді енгізіңіз")
        rad = st.slider(FEATURES[0], 0, 1000, 700)
        temp = st.slider(FEATURES[1], -20, 40, 20)
        cloud = st.slider(FEATURES[2], 0, 100, 20)
        wind = st.slider(FEATURES[3], 0.0, 15.0, 3.0)
        area = st.number_input(FEATURES[4], 5.0, 100.0, 30.0, step=1.0)
        eff = st.slider(FEATURES[5], 15.0, 23.0, 19.0)
        tilt = st.slider(FEATURES[6], 0, 60, 35)
        hours = st.number_input("Тәулігіне жұмыс сағаты", 1, 12, 6)
        price = st.number_input("Электр бағасы (теңге/кВт·сағ)", 1.0, 100.0, 25.0)

    x = pd.DataFrame([[rad, temp, cloud, wind, area, eff, tilt]], columns=FEATURES)
    power = float(model.predict(x)[0])
    daily = power * hours

    with right:
        st.subheader("Нәтиже")
        c1, c2 = st.columns(2)
        c1.metric("Қуат", f"{power:.2f} кВт")
        c2.metric("Тәулік бойы", f"{daily:.1f} кВт·сағ")
        c3, c4 = st.columns(2)
        c3.metric("Айына", f"{daily * 30:.0f} кВт·сағ")
        c4.metric("Айлық табыс", f"{daily * 30 * price:,.0f} ₸")
        co2 = daily * 365 * 0.5
        st.info(f"🌱 Жылына шамамен {co2:,.0f} кг CO₂ үнемделеді")

        st.write("**Бұлттылыққа тәуелділік**")
        cl = np.arange(0, 101, 5)
        grid = pd.concat([x] * len(cl), ignore_index=True)
        grid[FEATURES[2]] = cl
        st.line_chart(pd.DataFrame({"Қуат (кВт)": model.predict(grid)}, index=cl))

with tab2:
    st.subheader("Қолданылған модель")
    st.write("**Random Forest Regressor** (200 ағаш). Кіріс — 7 параметр, шығыс — қуат (кВт).")
    st.write("Деректер: физикалық формула негізінде жасалған 6000 жазба + 4% өлшеу шуы.")
    a, b = st.columns(2)
    a.metric("Тест (бөлінген 20%) R²", f"{metrics['r2']:.3f}")
    a.metric("Тест MAE", f"{metrics['mae']:.3f} кВт")
    b.metric("Жаңа деректер (1000) R²", f"{metrics['r2_new']:.3f}")
    b.metric("Жаңа деректер MAE", f"{metrics['mae_new']:.3f} кВт")

    st.write("**Параметрлердің маңыздылығы**")
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    st.bar_chart(imp)

    st.write("**Өз файлыңызбен тест (CSV)**")
    st.caption("Бағандар: " + ", ".join(FEATURES))
    f = st.file_uploader("CSV жүктеу", type="csv")
    if f:
        d = pd.read_csv(f)
        if all(c in d.columns for c in FEATURES):
            d["Болжам (кВт)"] = model.predict(d[FEATURES])
            st.dataframe(d)
        else:
            st.error("Бағандар атаулары сәйкес емес.")

with tab3:
    st.subheader("Шешімнің шектеулері")
    st.markdown("""
- Модель **синтетикалық деректерде** оқытылған; нақты станция деректерімен қайта оқыту қажет.
- Параметрлер диапазонынан тыс мәндерде (радиация >1000, т.б.) болжам сенімсіз.
- Қар, шаң, көлеңке, панельдің тозуы ескерілмейді.
- Бір сәттік қуатты болжайды; ауа райы болжамына байланысты тәуліктік болжам — жуық мән.
- Инвертор және желі шығындары есепке алынбаған.
""")