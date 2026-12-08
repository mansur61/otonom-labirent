
import time

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

from environment import MazeEnvironment
from sensors import VirtualSensor
from lidar import VirtualLidar
from algorithms.dijkstra import Dijkstra
from agent import MazeAgent

from algorithms.astar import AStar
from algorithms.qlearning import QLearning

import copy
import random
from benchmark import run_benchmark
from noise import GaussianNoise, bayes_obstacle
from kalman import simulate
from fuzzy import memberships, sugeno, mamdani, safe_speed
st.set_page_config(page_title="Otonom Zeki Sistemler", layout="wide")

def full_project():
    # ==========================================
    # 2. SESSION STATE
    # ==========================================

    defaults = {
        "steps": 0,
        "collisions": 0,
        "message": "Hareket bekleniyor",
        "path": [],
        "travelled_path": []
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if "env" not in st.session_state:
        st.session_state.env = MazeEnvironment()

    env = st.session_state.env

    sensor = VirtualSensor(env)
    lidar = VirtualLidar(env)
    planners = {
        "Dijkstra": Dijkstra(env),
        "A*": AStar(env)
    }
    if "qlearner" not in st.session_state:
        st.session_state.qlearner = QLearning(env)
    qlearner = st.session_state.qlearner
    qlearner.env = env
    agent = MazeAgent(env)

    directions = {
        "up": "Yukarı",
        "down": "Aşağı",
        "left": "Sol",
        "right": "Sağ"
    }


    # ==========================================
    # 3. MANUEL HAREKET VE SIFIRLAMA
    # ==========================================

    def move(action):

        if env.is_goal():
            return

        st.session_state.path = []

        if env.move(action):

            st.session_state.steps += 1
            st.session_state.message = "Hareket başarılı"

        else:

            st.session_state.collisions += 1
            st.session_state.message = "Engel algılandı"

        st.session_state.travelled_path = []


    def reset():

        env.reset()

        st.session_state.steps = 0
        st.session_state.collisions = 0
        st.session_state.path = []
        st.session_state.travelled_path = []
        st.session_state.message = "Sistem sıfırlandı"


    # ==========================================
    # 4. LABİRENT ÇİZİM FONKSİYONU
    # ==========================================

    def draw_maze():

        fig, ax = plt.subplots(figsize=(6, 6))

        matrix = (np.array(env.maze) == 1).astype(int)

        ax.imshow(
            matrix,
            cmap="Greys",
            vmin=0,
            vmax=1
        )

        row, col = env.position
        goal_row, goal_col = env.goal

        # Hedef noktası
        ax.scatter(
            goal_col,
            goal_row,
            color="green",
            marker="s",
            s=500,
            label="Hedef",
            zorder=3
        )

        ax.text(
            goal_col,
            goal_row,
            "G",
            color="white",
            ha="center",
            va="center",
            fontweight="bold",
            zorder=4
        )

        # Planlanan rota
        if st.session_state.path:

            path_rows = [
                p[0] for p in st.session_state.path
            ]

            path_cols = [
                p[1] for p in st.session_state.path
            ]

            ax.plot(
                path_cols,
                path_rows,
                color="dodgerblue",
                linestyle="--",
                linewidth=2.5,
                label="Planlanan rota",
                zorder=2
            )

        # Robotun gerçekten geçtiği yol
        if st.session_state.travelled_path:

            travelled_rows = [
                p[0] for p in st.session_state.travelled_path
            ]

            travelled_cols = [
                p[1] for p in st.session_state.travelled_path
            ]

            ax.plot(
                travelled_cols,
                travelled_rows,
                color="blue",
                linestyle="-",
                linewidth=3,
                label="Geçilen yol",
                zorder=3
            )

        # Canlı Lidar ışınları
        if show_lidar:

            distances = lidar.read()

            for action, distance in distances.items():

                dr, dc = env.actions[action]

                end_row = (
                    row + dr * distance / lidar.cell_size
                )

                end_col = (
                    col + dc * distance / lidar.cell_size
                )

                ax.plot(
                    [col, end_col],
                    [row, end_row],
                    color="red",
                    linestyle="--",
                    linewidth=1.8,
                    zorder=4
                )

                ax.scatter(
                    end_col,
                    end_row,
                    color="red",
                    s=25,
                    zorder=4
                )

        # Robot
        ax.scatter(
            col,
            row,
            color="dodgerblue",
            edgecolors="navy",
            linewidths=2,
            s=500,
            label="Robot",
            zorder=5
        )

        ax.text(
            col,
            row,
            "R",
            color="white",
            fontsize=12,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=6
        )

        # Koordinatlar
        ax.set_xticks(range(env.cols))
        ax.set_yticks(range(env.rows))

        ax.set_xticks(
            np.arange(-0.5, env.cols, 1),
            minor=True
        )

        ax.set_yticks(
            np.arange(-0.5, env.rows, 1),
            minor=True
        )

        ax.grid(
            which="minor",
            color="gray",
            linewidth=0.7
        )

        ax.set_xlim(-0.5, env.cols - 0.5)
        ax.set_ylim(env.rows - 0.5, -0.5)

        ax.tick_params(which="minor", length=0)

        ax.set_xlabel("Sütun")
        ax.set_ylabel("Satır")

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            ncol=2,
            fontsize=8
        )

        fig.tight_layout()

        # Aynı grafik alanını güncelle
        maze_placeholder.pyplot(fig)

        plt.close(fig)


    # ==========================================
    # 5. CANLI ROBOT BİLGİLERİ
    # ==========================================

    def update_robot_info():

        position_placeholder.metric(
            "Konum",
            str(env.position)
        )

        steps_placeholder.metric(
            "Adım Sayısı",
            st.session_state.steps
        )

        collisions_placeholder.metric(
            "Engel Denemesi",
            st.session_state.collisions
        )

        if env.is_goal():

            status_placeholder.success(
                "Hedefe ulaşıldı!"
            )

        elif st.session_state.message == "Engel algılandı":

            status_placeholder.error(
                st.session_state.message
            )

        else:

            status_placeholder.info(
                st.session_state.message
            )


    # ==========================================
    # 6. CANLI SENSÖR BİLGİLERİ
    # ==========================================

    def update_sensors():

        readings = sensor.read()

        for action, value in readings.items():

            placeholder = sensor_placeholders[action]

            if value == 1:

                placeholder.error(
                    f"{directions[action]}: Engel (1)"
                )

            else:

                placeholder.success(
                    f"{directions[action]}: Açık (0)"
                )


    # ==========================================
    # 7. CANLI LIDAR BİLGİLERİ
    # ==========================================

    def update_lidar():

        distances = lidar.read()

        for action, distance in distances.items():

            lidar_placeholders[action].metric(
                directions[action],
                f"{distance:.1f} m"
            )


    # ==========================================
    # 8. TÜM EKRANI GÜNCELLE
    # ==========================================

    def refresh_dashboard():

        draw_maze()

        update_robot_info()

        update_sensors()

        update_lidar()


    # ==========================================
    # 9. SAYFA BAŞLIĞI VE AYARLAR
    # ==========================================

    st.title("Otonom Labirent Ajanı")

    st.caption(
        "Otonom Zeki Sistemler | Yol Planlama | Sanal Sensörler"
    )

    with st.expander("Simülasyon Ayarları", expanded=True):

        st.header("Simülasyon Ayarları")

        selected_algorithm = st.selectbox(
            "Yol Planlama Algoritması",
            ["Dijkstra", "A*", "Q-Learning"],
            key="selected_algorithm",
            on_change=lambda: st.session_state.update(
                path=[],
                travelled_path=[]
            )
        )

        planner = qlearner if selected_algorithm == "Q-Learning" else planners[selected_algorithm]

        episodes = st.number_input("Eğitim episode sayısı", 100, 10000, 1000, 100)
        if st.button("Q-Learning Eğit"):
            qlearner = QLearning(env)
            with st.spinner("Ajan öğreniyor..."):
                qlearner.train(int(episodes))
            st.session_state.qlearner = qlearner
            st.session_state.path = []
            st.session_state.travelled_path = []
            st.session_state.message = "Q-Learning eğitimi tamamlandı."
            st.rerun()
        if selected_algorithm == "Q-Learning" and not qlearner.history:
            st.warning("Önce Q-Learning Eğit butonuna bas.")

        animation_delay = st.slider(
            "Adım bekleme süresi (saniye)",
            min_value=0.1,
            max_value=2.0,
            value=0.5,
            step=0.1
        )

        show_lidar = st.checkbox(
            "Lidar ışınlarını göster",
            value=True
        )

        st.divider()

        st.write("**Renk Açıklamaları**")

        st.markdown("""
        - 🔵 Robot
        - 🟢 Hedef
        - ⚫ Duvar
        - 🔴 Lidar ışınları
        - Mavi kesikli çizgi: Planlanan rota
        - Mavi düz çizgi: Geçilen yol
        """)


    # ==========================================
    # 10. ANA EKRAN
    # ==========================================

    left, right = st.columns([2, 1])


    # SOL PANEL
    with left:

        st.subheader("Labirent Ortamı")

        maze_placeholder = st.empty()


    # SAĞ PANEL
    with right:

        st.subheader("Robot Bilgileri")

        position_placeholder = st.empty()
        steps_placeholder = st.empty()
        collisions_placeholder = st.empty()

        st.divider()

        st.subheader("Manuel Hareket Kontrolü")

        st.button(
            "⬆ Yukarı",
            on_click=move,
            args=("up",),
            disabled=env.is_goal()
        )

        c1, c2, c3 = st.columns(3)

        c1.button(
            "⬅ Sol",
            on_click=move,
            args=("left",),
            disabled=env.is_goal()
        )

        c2.button(
            "⬇ Aşağı",
            on_click=move,
            args=("down",),
            disabled=env.is_goal()
        )

        c3.button(
            "➡ Sağ",
            on_click=move,
            args=("right",),
            disabled=env.is_goal()
        )

        st.button(
            "Sıfırla",
            on_click=reset
        )

        status_placeholder = st.empty()

        # Sanal sensörler
        st.divider()
        st.subheader("Sanal Sensörler")

        sensor_placeholders = {}

        for action in directions:

            sensor_placeholders[action] = st.empty()

        # Sanal Lidar
        st.divider()
        st.subheader("Sanal Lidar")

        lidar_col1, lidar_col2 = st.columns(2)

        lidar_placeholders = {
            "up": lidar_col1.empty(),
            "down": lidar_col2.empty(),
            "left": lidar_col1.empty(),
            "right": lidar_col2.empty()
        }


    # İlk ekran çizimi
    refresh_dashboard()


    # ==========================================
    # 11. OTONOM KONTROL PANELİ
    # ==========================================

    st.divider()

    st.subheader(
        f"Otonom Kontrol — {selected_algorithm}"
    )
    control1, control2 = st.columns(2)

    calculate_clicked = control1.button(
        "Rotayı Hesapla",
        use_container_width=True
    )

    start_clicked = control2.button(
        "▶ Otonom Başlat",
        type="primary",
        use_container_width=True,
        disabled=env.is_goal()
    )

    route_placeholder = st.empty()
    progress_placeholder = st.empty()
    live_placeholder = st.empty()


    def update_route_info():

        with route_placeholder.container():

            if st.session_state.path:

                st.metric(
                    "Planlanan Rota Maliyeti",
                    len(st.session_state.path) - 1
                )

                st.write(
                    "Planlanan rota:",
                    st.session_state.path
                )

            else:

                st.caption("Henüz rota hesaplanmadı.")


    # ==========================================
    # 12. ROTA HESAPLAMA
    # ==========================================

    if calculate_clicked:

        path = planner.find_path(
            env.position,
            env.goal
        )

        st.session_state.path = path
        st.session_state.travelled_path = []

        if path:

            st.session_state.message = (
                f"{selected_algorithm} rotası hesaplandı."
            )

        else:

            st.session_state.message = (
                "Henüz geçerli rota bulunamadı. Q-Learning seçiliyse eğitim yap veya episode sayısını artır."
            )

        refresh_dashboard()


    update_route_info()


    # ==========================================
    # 13. OTONOM HAREKET VE ANİMASYON
    # ==========================================

    if start_clicked:

        path = planner.find_path(
            env.position,
            env.goal
        )

        st.session_state.path = path
        st.session_state.travelled_path = []

        if not path:

            st.session_state.message = (
                "Henüz geçerli rota bulunamadı. Q-Learning seçiliyse eğitim yap veya episode sayısını artır."
            )

            live_placeholder.error(
                st.session_state.message
            )

            refresh_dashboard()
            update_route_info()

        else:

            st.session_state.travelled_path = [
                env.position
            ]

            st.session_state.message = (
                "Robot otonom olarak hareket ediyor..."
            )

            total = len(path) - 1

            progress = progress_placeholder.progress(0)

            update_route_info()
            refresh_dashboard()

            time.sleep(animation_delay)

            # Rotayı adım adım takip et
            for index, target in enumerate(path[1:], 1):

                success = agent.move_to(target)

                if not success:

                    st.session_state.collisions += 1

                    st.session_state.message = (
                        "Otonom hareket durduruldu."
                    )

                    live_placeholder.error(
                        "Robot ilerleyemedi."
                    )

                    refresh_dashboard()

                    break

                st.session_state.steps += 1

                st.session_state.travelled_path.append(
                    env.position
                )

                st.session_state.message = (
                    f"Otonom hareket: {index}/{total}"
                )

                # Robot, grafik ve sensörler canlı güncellenir
                refresh_dashboard()

                progress.progress(index / total)

                live_placeholder.info(
                    f"Robot konumu: {env.position} "
                    f"| Adım: {index}/{total}"
                )

                time.sleep(animation_delay)

            if env.is_goal():

                st.session_state.message = (
                    f"{selected_algorithm} ile hedefe ulaşıldı!"
                )

                refresh_dashboard()

            # Buton durumlarını da yenile
            st.rerun()


    # ==========================================
    # 14. SONUÇ
    # ==========================================

    if env.is_goal():

        progress_placeholder.progress(1.0)

        live_placeholder.success(
            f"Robot hedefe ulaştı! "
            f"Toplam hareket: {st.session_state.steps} | "
            f"Engel denemesi: {st.session_state.collisions}"
        )


    # 15. ALGORİTMA PERFORMANS KARŞILAŞTIRMASI
    st.divider()
    st.subheader("Algoritma Performans Karşılaştırması")
    st.caption("Her iki algoritma aynı başlangıç ve hedef ile çalıştırılır. Robot hareket ettirilmez.")

    if st.button("Algoritmaları Karşılaştır"):
        results = []
        for name, algorithm in planners.items():
            start_time = time.perf_counter()
            path = algorithm.find_path(env.start, env.goal)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            results.append({
                "Algoritma": name,
                "Rota Maliyeti": len(path) - 1 if path else None,
                "İncelenen Düğüm": getattr(algorithm, "visited_count", None),
                "Süre (ms)": round(elapsed_ms, 6)
            })
        st.session_state.comparison_results = results

    if "comparison_results" in st.session_state:
        results = st.session_state.comparison_results
        st.dataframe(results, use_container_width=True, hide_index=True)
        if any(item["İncelenen Düğüm"] is None for item in results):
            st.warning("Düğüm karşılaştırması için her iki algoritmada visited_count sayacı bulunmalıdır.")
        for metric in ("Rota Maliyeti", "İncelenen Düğüm", "Süre (ms)"):
            if any(item[metric] is None for item in results):
                continue
            fig, ax = plt.subplots(figsize=(7, 3))
            bars = ax.bar([item["Algoritma"] for item in results],
                          [item[metric] for item in results],
                          color=["gray", "dodgerblue"])
            ax.bar_label(bars, fmt="%.6f" if metric == "Süre (ms)" else "%g")
            ax.set_ylabel(metric)
            ax.set_title(metric + " karşılaştırması")
            ax.margins(y=0.2)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        st.caption("Süre yalnızca rota hesaplamasını içerir; animasyon süresi dahil değildir. Tek ölçüm donanım ve sistem yüküne göre değişebilir.")


    st.divider()
    st.subheader("Q-Learning Eğitim Sonuçları")
    if qlearner.history:
        history = qlearner.history
        recent = history[-100:]
        st.metric("Son 100 episode başarı oranı", f"{100*sum(x['success'] for x in recent)/len(recent):.1f}%")
        st.metric("Son 100 episode ortalama hareket denemesi", f"{sum(x['steps'] for x in recent)/len(recent):.2f}")
        for field, label in [("reward", "Toplam ödül"), ("steps", "Hareket denemesi"), ("epsilon", "Keşif olasılığı")]:
            st.write(label)
            st.line_chart([x[field] for x in history])
            st.caption({'reward':'Ödül yükselirse politika iyileşiyor olabilir.','steps':'Adım azalması daha verimli denemeleri gösterir; başarıyla birlikte okunmalı.','epsilon':'Keşif olasılığı azalır, öğrenilmiş hareketler daha sık seçilir.'}[field])
        st.write("Robotun mevcut konumundaki Q değerleri")
        st.dataframe([{"Hareket": a, "Q": float(qlearner.q[env.position][i])} for i,a in enumerate(qlearner.actions)], hide_index=True)
        learned = qlearner.find_path(env.start, env.goal)
        st.write("Öğrenilen rota:", learned if learned else "Geçerli rota henüz öğrenilmedi.")
    else:
        st.info("Eğitim sonuçlarını görmek için sol menüden Q-Learning Eğit butonuna bas.")

    # Ders 07: ölçüm belirsizliği deneyi (ideal navigasyondan bağımsız)
    from noise import GaussianNoise, bayes_obstacle
    st.divider()
    st.subheader('Ders 07 — Sensör Gürültüsü ve Bayes')
    st.caption('Bu deney ideal Lidar ve navigasyon akışını değiştirmez.')
    direction = st.selectbox('Ölçüm yönü', list(directions), format_func=lambda a: directions[a])
    sigma = st.slider('Gürültü standart sapması (m)', 0.0, 0.5, 0.1, 0.01)
    count = st.slider('Ölçüm sayısı', 10, 1000, 100, 10)
    if st.button('Gürültülü ölçüm üret'):
        truth = lidar.read()[direction]
        values = GaussianNoise(sigma).sample(truth, count)
        st.session_state.noise_experiment = (truth, values, sigma, direction, env.position)
    if 'noise_experiment' in st.session_state:
        truth, values, used_sigma, used_direction, position = st.session_state.noise_experiment
        st.caption(f'Deney konumu: {position} | Yön: {directions[used_direction]} | Model σ: {used_sigma:.2f} m')
        cols = st.columns(4)
        for col, label, value in zip(cols, ['Gerçek mesafe (m)', 'Ortalama (m)', 'Varyans (m²)', 'Standart sapma (m)'], [truth, np.mean(values), np.var(values), np.std(values)]):
            col.metric(label, f'{value:.4f}')
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(values, label='Gürültülü ölçüm')
        ax.axhline(truth, linestyle='--', label='Gerçek mesafe')
        ax.set(xlabel='Ölçüm', ylabel='Mesafe (m)')
        ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(values, bins=20, edgecolor='white')
        ax.axvline(truth, linestyle='--', label='Gerçek mesafe')
        ax.set(xlabel='Mesafe (m)', ylabel='Frekans')
        ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.caption('Zaman grafiğinde referans etrafındaki sapmalar gürültüyü; histogramda genişlik standart sapmayı gösterir.')
        st.caption('Ham Gauss örnekleri negatif olabilir; fiziksel mesafe olarak kullanılmaz.')
    st.subheader('Bayes — Engel olasılığı')
    p = st.slider('Önceki duvar olasılığı', 0.0, 1.0, 0.3, 0.01)
    d = st.slider('Doğru uyarı olasılığı', 0.0, 1.0, 0.9, 0.01)
    f = st.slider('Yanlış uyarı olasılığı', 0.0, 1.0, 0.1, 0.01)
    posterior = bayes_obstacle(p, d, f)
    if posterior is None:
        st.warning('Uyarı olasılığı sıfır: posterior tanımsız.')
    else:
        st.metric('Uyarı sonrası duvar olasılığı', f'{posterior:.2%}', f'{100*(posterior-p):+.2f} yüzde puan')

    # Ders 08 — bağımsız doğrusal konum kestirimi deneyi
    from kalman import simulate
    st.divider()
    st.subheader('Ders 08 — Kalman Filtresi')
    st.caption('Sabit hızlı 1B koridor deneyi; mevcut labirent navigasyonunu değiştirmez.')
    ks = st.slider('Süreç ivme gürültüsü σ (m/s²)', 0.0, 1.0, 0.1, 0.05, key='kf_q')
    rs = st.slider('Konum sensörü gürültüsü σ (m)', 0.1, 3.0, 0.5, 0.1, key='kf_r')
    n = st.slider('Zaman adımı sayısı', 20, 200, 60, 10, key='kf_n')
    truth, measured, estimated, speeds, uncertainty = simulate(n, ks, rs)
    a,b = st.columns(2)
    a.metric('Ham ölçüm RMSE (m)', f'{np.sqrt(np.mean((measured-truth)**2)):.3f}')
    b.metric('Kalman RMSE (m)', f'{np.sqrt(np.mean((estimated-truth)**2)):.3f}')
    t = np.arange(1,n+1)
    fig, ax = plt.subplots(figsize=(9,4))
    ax.plot(t,truth,label='Gerçek konum'); ax.plot(t,measured,'.',label='Ölçüm'); ax.plot(t,estimated,label='Kalman')
    ax.fill_between(t,estimated-2*uncertainty,estimated+2*uncertainty,alpha=.15,label='Tahmin ±2σ')
    ax.set(xlabel='Zaman (s)',ylabel='Konum (m)'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,3))
    ax.plot(t,measured-truth,label='Ham hata'); ax.plot(t,estimated-truth,label='Kalman hatası'); ax.axhline(0,color='gray'); ax.set(xlabel='Zaman (s)',ylabel='Hata (m)'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.line_chart({'Tahmini hız':speeds,'Gerçek hız':np.ones(n)})
    st.caption('Konum çizgilerini referansa yakınlık, hata grafiğini sıfıra yakınlık, hız grafiğini 1 m/s referansı ile yorumla. RMSE karşılaştırması bu deneyin nicel ölçütüdür.')
    st.caption('Sabit seed 42 ile aynı ayarlar tekrar üretilebilir. Q model belirsizliğidir; gerçek hareket bu deneyde sabit hızlıdır.')

    # Ders 09 — Bulanık mantık hız kontrolü deneyi
    from fuzzy import memberships, sugeno, mamdani, safe_speed
    st.divider()
    st.subheader('Ders 09 — Bulanık Mantık')
    st.caption('Hız önerisi deneyi; mevcut hücre tabanlı navigasyon ve animasyon değiştirilmez.')
    fdir = st.selectbox('Lidar yönü', list(directions), format_func=lambda a: directions[a], key='fuzzy_dir')
    source = st.radio('Mesafe kaynağı', ['Lidar', 'Manuel'], horizontal=True, key='fuzzy_source')
    fd = float(lidar.read()[fdir]) if source == 'Lidar' else st.slider('Deney mesafesi (m)', 0., 4., 1., .05, key='fuzzy_distance')
    method = st.radio('Kontrol yöntemi', ['Sugeno', 'Mamdani'], horizontal=True, key='fuzzy_method')
    w = memberships(fd)
    for col, name, value in zip(st.columns(3), ['Yakın', 'Orta', 'Uzak'], w):
        col.metric(name, f'{value:.2f}')
    ms, vx, aggregate = mamdani(fd)
    for col, name, value in zip(st.columns(3), ['Sugeno (m/s)', 'Mamdani (m/s)', 'Güvenlik sonrası komut (m/s)'], [sugeno(fd), ms, safe_speed(fd, method)]):
        col.metric(name, f'{value:.3f}')
    if fd <= .5:
        st.warning('Güvenlik kuralı: dur. Komşu hücreye hareket edilmemeli.')
    xx = np.linspace(0, max(3.5, fd), 201)
    fig, ax = plt.subplots(figsize=(8,3))
    for name, vals in zip(['Yakın','Orta','Uzak'], np.array([memberships(d) for d in xx]).T):
        ax.plot(xx, vals, label=name)
    ax.axvline(fd, linestyle='--', label='Ölçüm'); ax.set(xlabel='Mesafe (m)', ylabel='Üyelik'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,3))
    ax.fill_between(vx, aggregate, alpha=.3); ax.axvline(ms, linestyle='--', label='Ağırlık merkezi'); ax.set(xlabel='Hız (m/s)', ylabel='Birleşik üyelik'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,3))
    ax.plot(xx, [sugeno(d) for d in xx], label='Sugeno'); ax.plot(xx, [mamdani(d)[0] for d in xx], label='Mamdani'); ax.set(xlabel='Mesafe (m)', ylabel='Önerilen hız (m/s)'); ax.legend(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)

    st.caption('Üyelik grafiği aktif kuralları, birleşik küme Mamdani ağırlık merkezini, hız eğrileri iki yöntemin farklı çıktısını gösterir.')
    # DERS 10 — Bağımsız performans deneyi
    from benchmark import run_benchmark
    st.divider()
    st.subheader('Ders 10 — Değişen ortama uyum deneyi')
    st.caption('10 bağımsız eğitim; her eğitim 1000 episode. Mevcut robot ve Q tablosu korunur.')
    if st.button('Performans deneyini çalıştır', key='final_benchmark_button'):
        with st.spinner('Algoritmalar test ediliyor...'):
            st.session_state.final_benchmark_results = run_benchmark(env, QLearning)
    if isinstance(st.session_state.get('final_benchmark_results'), tuple):
        searches, policies = st.session_state.final_benchmark_results
        st.dataframe(searches, hide_index=True)
        summary = []
        for label in ['Orijinal', 'Yeni engel', 'Yeniden eğitim']:
            group = [r for r in policies if r['Ortam'] == label]
            successful = [r for r in group if r['Basari']]
            summary.append({'Ortam': label, 'Başarı (%)': 100*len(successful)/len(group),
                            'Başarılı rota ortalaması': float(np.mean([r['Adim'] for r in successful])) if successful else None,
                            'Ortalama engel denemesi': float(np.mean([r['Engel'] for r in group]))})
        st.dataframe(summary, hide_index=True)
        st.bar_chart({r['Ortam']: [r['Başarı (%)']] for r in summary})
        st.caption('Başarı düşüşü ortam değişiminin etkisini, yeniden eğitim sonrası artış adaptasyonu gösterir.')
        st.dataframe(policies, hide_index=True)
        st.caption('Arama süreleri 100 tekrarın medyanıdır; politika ve eğitim süreleri ayrı raporlanır. Animasyon dahil değildir.')

# Independent lesson environments: no shared robot or Q-table between tabs.
def world(key):
    if key not in st.session_state:
        st.session_state[key] = MazeEnvironment()
    return st.session_state[key]

def plot_world(e, path=(), size=1., rays=False, slot=None):
    fig, ax = plt.subplots(figsize=(5,4))
    ax.imshow((np.array(e.maze)==1).astype(int), cmap='Greys', vmin=0,vmax=1)
    if path:
        ax.plot([p[1] for p in path],[p[0] for p in path], 'b--', linewidth=2)
    r,c=e.position; gr,gc=e.goal
    ax.scatter(gc,gr,c='green',marker='s',s=180); ax.scatter(c,r,c='dodgerblue',s=180)
    if rays:
        for a,d in VirtualLidar(e,cell_size=size).read().items():
            dr,dc=e.actions[a]; ax.plot([c,c+dc*d/size],[r,r+dr*d/size],'r--')
    ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows))
    ax.set_xticks(np.arange(-.5,e.cols,1),minor=True); ax.set_yticks(np.arange(-.5,e.rows,1),minor=True)
    ax.grid(which='minor',alpha=.5); ax.set_title(f'Hücre: {size:g} m | Konum: {e.position}')
    (slot if slot is not None else st).pyplot(fig); plt.close(fig)

def manual(e,k):
    cols=st.columns(5)
    for col,(a,label) in zip(cols,zip(['up','down','left','right'],['↑','↓','←','→'])):
        if col.button(label,key=k+a):
            if not e.is_goal() and not e.move(a): st.warning('Engel veya sınır.')
    if cols[4].button('Sıfırla',key=k+'reset'): e.reset()

def route_demo(e,k,algorithm,size=1.):
    delay=st.slider('Animasyon gecikmesi',0.05,1.,0.2,key=k+'delay')
    slot=st.empty(); path=st.session_state.get(k+'path',[])
    if st.button('Rotayı hesapla',key=k+'calc'):
        path=algorithm.find_path(e.position,e.goal); st.session_state[k+'path']=path
        if not path: st.warning('Geçerli rota bulunamadı. Q-Learning için önce eğitim gerekir.')
    if st.button('Robotu çalıştır',key=k+'run'):
        e.reset(); path=algorithm.find_path(e.start,e.goal); st.session_state[k+'path']=path
        for target in path[1:]:
            if not MazeAgent(e).move_to(target): break
            plot_world(e,path,size,True,slot); time.sleep(delay)
        if not path: st.warning('Geçerli rota bulunamadı.')
    plot_world(e,path,size,True,slot)
    if path: st.write(f'Rota: {len(path)-1} adım / {(len(path)-1)*size:g} m',path)
    if e.is_goal(): st.success('Hedefe ulaşıldı.')

WEEKS = [('Ajan, matris ve vektör', 'Robotu ve ortamı temsil etmek.', 'Ajan: hedefe ulaşan yazılım robotu. Matris: 0 açık, 1 duvar, 2 başlangıç, 3 hedef. Vektör: (satır, sütun) ve hareket farkı.', 'Hareket denklemi: yeni konum = mevcut konum + yön vektörü. Algı sensörlerden, karar algoritmalardan, eylem move() fonksiyonundan gelir.', 'Ayrık hareket: hücre hücre ilerleme; bizim modelimiz. Sürekli kinematik: konum ve açının zamanla değişimi. Jacobian: hareket değişiminin konum/hıza etkisini veren türev matrisi. İkisi de gereksiz; konumu vektör toplamasıyla buluyoruz.', 'Sağ hareket: (0,0)+(0,1)=(0,1). Duvara hareket reddedilir.'), ('Sanal sensörler', 'Komşu engelleri algılamak.', 'İkili sensör: dört yönde 0 açık, 1 engel veya sınır.', 'Ölçüm modeli z=h(x)+v: x gerçek durum, h sensör modeli, z ölçüm, v hata. İdeal sanal sensörde v=0; komşu hücre doğrudan kontrol edilir.', 'Kamera görüntü, radar radyo dalgasıyla mesafe/hız, GPS uyduyla konum, IMU ivme ve açısal hız ölçer. Bunlar modellenmedi: harita ve konum kesin, dört komşunun engel bilgisi yeterli.', 'Başlangıçta yalnız sağ açık. Robot hareket edince dört değer değişir.'), ('Lidar ve rotasyon', 'Engelin uzaklığını ölçmek.', 'Lidar: ışıkla mesafe ölçümü. Gerçekte ToF d=cΔt/2; simülasyonda d=(k−0,5)L. k engelin hücre uzaklığı, L hücre boyutu.', 'Mesafe denklemi d=(k−0,5)L: k engelin kaç hücre ötede olduğu, L hücre kenarıdır. Yarım hücre çıkarılır çünkü ölçüm merkezden duvar yüzeyine yapılır.', 'ToF ışığın gidiş-dönüş süresinden mesafe bulur. Rotasyon yön değişimidir; 360° tarama tüm açıları ölçer. Gerçek lazer ve sürekli açı yok: dört sabit yön ve hücre sayımı yeterli.', 'Komşu duvar 1 m hücrede 0,5 m; 2 m hücrede 1 m. Kırmızı çizgi uzadıkça engel uzaklaşır.'), ('Dijkstra', 'Bilinen haritada en kısa rotayı bulmak.', 'Graf: açık hücre düğüm, komşuluk kenar, her hareket maliyeti 1. Dijkstra en düşük birikmiş maliyeti önce inceler.', 'Maliyet güncellemesi d(v)=min(d(v), d(u)+w): u mevcut, v komşu düğüm, w hareket maliyeti. Daha ucuz yol bulunursa kayıt güncellenir.', 'BFS (genişlik öncelikli arama) katman katman ilerler; eşit maliyette en kısa yolu bulur. Dijkstra seçildi: farklı negatif olmayan hareket maliyetlerine de genişletilebilir.', 'Kesikli çizgi rota; orijinal haritada 8 hareket. Düğüm sayısı robotun hareket sayısı değildir.'), ('A*', 'Hedefe yönelik arama ile gereksiz incelemeyi azaltmak.', 'f=g+h: g şimdiye kadarki maliyet, h kalan maliyet tahmini. Manhattan = satır ve sütun farklarının mutlak toplamı.', 'A* öncelik denklemi f=g+h: g kat edilen maliyet, h hedefe kalan tahmin. En küçük f önce incelenir; böylece hedefe yönelik arama yapılır.', 'Öklid iki nokta arasındaki düz çizgi mesafesidir. Manhattan yatay ve düşey farkların toplamıdır. Çapraz hareket olmadığı için Manhattan daha sıkı bir alt sınır sağlar.', 'Aynı 8 adım; örnek 17 yerine 9 düğüm. Daha az düğüm her zaman daha kısa süre demek değildir.'), ('Q-Learning', 'Deneyimden hareket politikası öğrenmek.', 'Episode: başlangıçtan hedefe veya 200 hareket denemesi sınırına kadar bir eğitim turu. Q-table: her konum ve yön için beklenen ödül değeri.', 'Ödül tasarımı: hedef +100 ulaşmayı teşvik eder; engel −10 geçersiz hareketi caydırır; adım −1 gereksiz dolaşmayı azaltır. Bunlar seçilmiş deney değerleridir.', 'Q değeri beklenen toplam indirgenmiş ödüldür. Eğitimden sonra en yüksek Q değerli yön seçilir; çünkü öğrenilen politikaya göre en avantajlı harekettir. A* ise haritadan rota hesaplar, öğrenmez.', 'Ödül artışı, deneme sayısı azalması ve son 100 turun başarısı birlikte okunur. Q değeri olasılık değildir.'), ('Gauss ve Bayes', 'Sensör belirsizliğini ayrı deneyde incelemek.', 'Gauss: ölçüm hatasını ortalama ve standart sapma (σ) ile modelleyen dağılım. Bayes: yeni kanıtla önceki olasılığı günceller.', 'Bayes teoremi P(A|B)=P(B|A)P(A)/P(B): A engel, B sensör uyarısı. Önceki engel olasılığını uyarının güvenilirliğine göre günceller.', 'Deterministik: aynı durum ve eylem aynı sonucu verir. Ana labirent böyle çalışır; Gauss ve Bayes yalnız belirsizlik deneyinde kullanılır. Gauss her hata türünü temsil etmez.', 'σ büyürse ölçümler daha çok saçılır. Önsel %30, doğru uyarı %90, yanlış uyarı %10 → uyarı sonrası %79,4 engel olasılığı.'), ('Kalman filtresi', 'Gürültülü ölçümden konum ve hız kestirmek.', 'Kalman: hareket modeliyle tahmin yapar, ölçümle düzeltir. RMSE: gerçek değerden sapmanın kareli ortalamasının karekökü.', 'Kalman kazancı K, tahmin ile ölçüm arasındaki düzeltmenin ağırlığını belirler. Ölçüm güvenilir olduğunda ölçüme daha fazla ağırlık verilir.', 'EKF, doğrusal olmayan hareket/ölçüm modelini yerel olarak doğrusallaştırır. SLAM, bilinmeyen haritayı oluştururken konumu kestirir. Koridor modeli doğrusal; ana harita ve konum biliniyor.', 'Gerçek çizgiye yakınlık ve düşük RMSE daha iyi kestirim demektir. Her gürültü ayarında iyileşme garanti değildir.'), ('Bulanık mantık', 'Mesafeye göre kademeli hız önerisi üretmek.', 'Üyelik: mesafenin yakın/orta/uzak kavramına uyumu (0–1). Mamdani birleşik üyelikten merkez; Sugeno ağırlıklı sayısal ortalama üretir.', 'Sugeno ağırlıklı ortalaması: hız = Σ(üyelik × kural hızı)/Σüyelik. Birden fazla aktif kuralın önerisini tek hızda birleştirir.', 'Keskin eşik tek sınırda aniden karar değiştirir. Bulanık mantık kademeli öneri verir. Sugeno sayısal çıktı, Mamdani üyelik kümeleriyle karşılaştırma sağlar; ana hareket kontrolüne bağlı değildir.', '1 m mesafede Sugeno 0,4 m/s. Mesafe arttıkça öneri genellikle artar; güvenlik eşiği ayrı uygulanır.'), ('Performans ve adaptasyon', 'Planlama ile öğrenmeyi aynı koşullarda karşılaştırmak.', 'Adım: hareket sayısı; düğüm: aramada incelenen hücre; seed: rastgelelik başlangıcı; başarı: hedefe erişim.', '10 eğitim farklı rastgele başlangıçlarla tekrarlanır; 100 süre ölçümünün medyanı uç değer etkisini azaltır. Bunlar deney tasarımı seçimleridir.', 'Medyan sıralı ölçümlerin ortasındaki değerdir; uç sürelerden daha az etkilenir. Seed rastgele deneyin başlangıç değeridir. Tek ölçüm yerine tekrar kullanılır; eğitim ve rota süreleri ayrıdır.', 'Yeni duvar sonrası Dijkstra/A* yeniden planlar; eski Q politikası başarısız olabilir. Yeniden eğitim otomatik adaptasyon değildir.')]
FOLDERS = [('app.py', 'Streamlit ekranları, dersler ve deneyler'), ('environment.py', 'Matris, konum, duvar kontrolü ve hareket'), ('agent.py', 'Planlanan hücreye hareket komutu'), ('sensors.py / lidar.py', 'İkili engel ve mesafe algısı'), ('algorithms/dijkstra.py / astar.py', 'Haritadan rota planlama'), ('algorithms/qlearning.py', 'Ödül ile politika öğrenme'), ('noise.py / kalman.py / fuzzy.py', 'Bağımsız belirsizlik, kestirim ve hız deneyleri'), ('benchmark.py', 'Performans ve yeni engel deneyleri'), ('main.py / .venv', 'Terminal testi / Python sanal ortamı')]

def introduction():
    st.header('Giriş — Proje ve klasör yapısı')
    st.write('Amaç: labirentte harita tabanlı rota planlama ile deneyimden öğrenmeyi karşılaştırmak.')
    st.table([{'Dosya / klasör': f, 'Projede görevi': d} for f,d in FOLDERS])
    st.markdown('**Ana akış:** ortam → karar (Dijkstra / A* / Q-Learning) → hareket → ortam. Sanal sensörler çevreyi gösterir; planlayıcılar haritayı, Q-Learning konumu ve ödülü kullanır.')
    st.caption('Gauss, Bayes, Kalman ve bulanık mantık ayrı deneylerdir; ana navigasyona entegre değildir.')

def week_intro(n):
    title, goal, definition, implementation, reason, interpretation = WEEKS[n-1]
    st.markdown('**Hedef:** '+goal)
    st.markdown('**Nedir?** '+definition)
    st.markdown('**Yöntem ve gerekçe:** '+implementation)
    st.markdown('**Neden bu yöntem?** '+reason)
    st.markdown('**Gösterim ve yorum:** '+interpretation)
    st.divider()

def lesson(n):
    k=f'L{n}_'; e=world(k+'env')
    titles=['Ajan, matris ve vektör','Sanal sensörler','Lidar ve rotasyon','Dijkstra','A*','Q-Learning','Gauss ve Bayes','Kalman','Bulanık mantık','Performans analizi']
    st.header(f'Hafta {n:02d} — {titles[n-1]}'); week_intro(n)
    if n<=3:
        manual(e,k); plot_world(e,rays=n==3)
    if n==1:
        st.write('Mavi: robot; yeşil: hedef; siyah: duvar. Oklar hareket vektörünü uygular.'); st.latex(r'p_{yeni}=p+\Delta p'); st.dataframe(e.maze); st.write(e.actions)
    elif n==2:
        st.write('0: açık, 1: engel veya sınır.'); st.json(VirtualSensor(e).read()); st.latex(r'z=h(x)+v')
    elif n==3:
        st.json(VirtualLidar(e).read()); st.caption('Gerçek Lidar uçuş süresi denklemi: c ışık hızı, Δt gidiş-dönüş süresi; ikiye bölme tek yön mesafesini verir. Simülasyonda hücre sayımı kullanılır.'); st.latex(r'd=c\Delta t/2'); ns=st.slider('Gidiş dönüş süresi (ns)',1,100,20,key=k+'tof'); st.metric('Mesafe (m)',ns*.15)
        angle=st.slider('Rotasyon (derece)',0,360,90,key=k+'angle'); a=np.deg2rad(angle); st.write('Döndürülmüş (1,0) vektörü:',np.round([np.cos(a),np.sin(a)],3))
    elif n in (4,5):
        st.latex(r'd(v)=\min(d(v),d(u)+w(u,v))' if n==4 else r'f(n)=g(n)+h(n)'); route_demo(e,k,Dijkstra(e) if n==4 else AStar(e))
        if n==5:
            rows=[]
            for name,alg in [('Dijkstra',Dijkstra(e)),('A*',AStar(e))]:
                p=alg.find_path(e.start,e.goal); rows.append({'Algoritma':name,'Adım':len(p)-1 if p else None,'Düğüm':getattr(alg,'visited_count',None)})
            st.dataframe(rows)
    elif n==6:
        st.caption('Q-Learning güncelleme denklemi: mevcut Q değeri, alınan ödül ve sonraki durumun en iyi Q değeriyle düzeltilir. α güncelleme oranı, γ gelecekteki ödülün ağırlığıdır; hedefte gelecek ödül sıfırdır.'); st.latex(r'Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max Q(s\prime,a\prime)-Q(s,a)]'); q=st.session_state.get(k+'q')
        ep=st.number_input('Eğitim turu (episode)',100,10000,1000,100,key=k+'ep')
        if st.button('Eğit',key=k+'train'):
            q=QLearning(e); q.train(int(ep)); st.session_state[k+'q']=q; st.session_state[k+'path']=[]
        if q is not None:
            st.line_chart([r['reward'] for r in q.history]); st.caption('Ödül: yükselen eğilim daha iyi politika; tek episode dalgalanabilir.')
            st.line_chart([r['steps'] for r in q.history]); st.caption('Adım: azalan eğilim daha kısa denemeler; başarısız episode sınırda kalabilir.')
            recent=q.history[-100:]; st.metric('Son 100 eğitim turu başarı oranı',f"{100*np.mean([r['success'] for r in recent]):.1f}%"); st.dataframe([{'Konum':str((r,c)), **{name:float(q.q[r,c,i]) for i,name in enumerate(q.actions)}} for r in range(e.rows) for c in range(e.cols) if e.is_valid((r,c))]); st.caption('Her satır bir konum, her yönün Q değeri beklenen ödüldür. En yüksek değer tercih edilir; çünkü öğrenilen politikada beklenen toplam indirgenmiş ödülü en yüksek olan harekettir.'); route_demo(e,k,q)
        else: st.info('Önce ajanı eğit.')
    elif n==7:
        st.caption('Bayes teoremi: P(A) önsel engel olasılığı, P(B|A) engel varken uyarı olasılığı, P(B) toplam uyarı olasılığıdır. P(A|B) uyarı sonrası engel olasılığıdır.'); st.latex(r'P(A|B)=P(B|A)P(A)/P(B)'); sigma=st.slider('Gürültü σ',0.,1.,.1,key=k+'sigma'); vals=GaussianNoise(sigma,seed=42).sample(2.,100); st.line_chart({'Gürültülü ölçüm':vals,'Gerçek mesafe':np.full(100,2.)}); st.caption('Yatay eksen ölçüm sırası, dikey eksen metre. Gerçek 2 m çizgisinden sapma ölçüm hatasıdır.'); st.write('Ortalama',float(np.mean(vals)),'Varyans',float(np.var(vals)))
        p=st.slider('Önsel',0.,1.,.3,key=k+'p'); d=st.slider('Doğru uyarı',0.,1.,.9,key=k+'d'); f=st.slider('Yanlış uyarı',0.,1.,.1,key=k+'f'); st.write('Uyarı sonrası engel olasılığı (posterior):',bayes_obstacle(p,d,f)); st.caption('Önsel: uyarı öncesi engel olasılığı. Doğru uyarı: engel varken alarm. Yanlış uyarı: engel yokken alarm.')
    elif n==8:
        st.caption('Kalman kazancı denklemi: P⁻ tahmin belirsizliği, H ölçüm modeli, R ölçüm gürültüsü kovaryansı; K ölçüm düzeltmesinin ağırlığını belirler.'); st.latex(r'K=P^-H^T(HP^-H^T+R)^{-1}'); q=st.slider('Süreç σ',0.,1.,.1,key=k+'q'); r=st.slider('Ölçüm σ',.1,3.,.5,key=k+'r'); truth,z,x,v,u=simulate(60,q,r); st.line_chart({'Gerçek':truth,'Ölçüm':z,'Kalman':x}); st.caption('Yatay eksen zaman adımı, dikey eksen metre. Kalman çizgisini gerçek konumla karşılaştır.'); st.line_chart({'Ham hata':z-truth,'Kalman hatası':x-truth}); st.caption('Sıfıra yakın hata daha iyidir.'); st.write('RMSE ham / Kalman:',float(np.sqrt(np.mean((z-truth)**2))),float(np.sqrt(np.mean((x-truth)**2))))
    elif n==9:
        d=st.slider('Mesafe (m)',0.,4.,1.,.05,key=k+'d'); st.write(dict(zip(['Yakın','Orta','Uzak'],memberships(d)))); m,x,y=mamdani(d); st.line_chart({'Birleşik üyelik':y}); st.caption('Yatay indeks 0–1000, hız 0–1 m/s; ağırlık merkezi Mamdani çıktısıdır.'); st.write('Sugeno:',sugeno(d),'Mamdani:',m,'Güvenli hız:',safe_speed(d)); st.caption('Bağımsız hız önerisi deneyi.')
    else:
        st.write('Aynı ortamda rota, düğüm, eğitim ve adaptasyon karşılaştırması.')
        if st.button('Deneyi çalıştır',key=k+'bench'):
            with st.spinner('Deney çalışıyor...'): st.session_state[k+'result']=run_benchmark(e,QLearning)
        if k+'result' in st.session_state:
            a,b=st.session_state[k+'result']; st.dataframe(a); st.dataframe(b); st.caption('Başarı 1 hedefe ulaşıldığını, 0 başarısızlığı gösterir. Başarısız denemelerin adım sayısı rota uzunluğu değildir.')
            summary={label:100*np.mean([r['Basari'] for r in b if r['Ortam']==label]) for label in ['Orijinal','Yeni engel','Yeniden eğitim']}; st.bar_chart(summary); st.caption('Eski politika ile yeniden eğitim başarısını karşılaştır; sonuç yalnız bu deney koşulları için geçerlidir.')

def random_world(rows,cols,density,seed):
    rng=random.Random(seed); e=MazeEnvironment(); e.rows=rows; e.cols=cols; e.start=(0,0); e.goal=(rows-1,cols-1); e.position=e.start
    # Reserve a randomly shuffled monotone route, guaranteeing reachability.
    moves=[(1,0)]*(rows-1)+[(0,1)]*(cols-1); rng.shuffle(moves); r=c=0; protected={(r,c)}
    for dr,dc in moves: r+=dr; c+=dc; protected.add((r,c))
    e.maze=[[int((r,c) not in protected and rng.random()<density) for c in range(cols)] for r in range(rows)]; e.maze[0][0]=2; e.maze[-1][-1]=3
    return e

def tests():
    st.header('Farklı Testler — Dinamik Labirent'); k='test_'; e=world(k+'env')
    rows=st.slider('Satır',5,15,5,key=k+'rows'); cols=st.slider('Sütun',5,15,5,key=k+'cols'); density=st.slider('Duvar olasılığı',0.,.8,.35,key=k+'density'); size=st.selectbox('Hücre / duvar kenarı (m)',[1.,2.,3.],key=k+'size')
    if st.button('Rastgele labirent oluştur',key=k+'random'):
        seed=random.randrange(2**32); e=random_world(rows,cols,density,seed); st.session_state[k+'env']=e; st.session_state[k+'seed']=seed; st.session_state.pop(k+'q',None); st.session_state[k+'path']=[]
        for a in ['Dijkstra','A*','Q-Learning']: st.session_state[k+a+'path']=[]
        st.session_state.pop(k+'r',None); st.session_state.pop(k+'c',None)
    st.caption(f"Seed: {st.session_state.get(k+'seed','Orijinal')} | Alan: {e.rows*size:g} × {e.cols*size:g} m")
    r=st.number_input('Duvar satırı',0,e.rows-1,0,key=k+'r'); c=st.number_input('Duvar sütunu',0,e.cols-1,0,key=k+'c')
    if st.button('Duvar ekle / kaldır',key=k+'wall'):
        if (r,c) in (e.start,e.goal): st.warning('Başlangıç ve hedef değiştirilemez.')
        else:
            e.maze[r][c]=0 if e.maze[r][c]==1 else 1; e.reset()
            for a in ['Dijkstra','A*','Q-Learning']: st.session_state[k+a+'path']=[]
    name=st.radio('Algoritma',['Dijkstra','A*','Q-Learning'],horizontal=True,key=k+'alg'); q=st.session_state.get(k+'q')
    ep=st.number_input('Eğitim episode',100,20000,2000,100,key=k+'ep')
    if st.button('Q-Learning eğit / yeniden eğit',key=k+'train'):
        if q is None: q=QLearning(e)
        q.env=e; q.train(int(ep),max_steps=max(200,e.rows*e.cols*4)); st.session_state[k+'q']=q; st.session_state[k+'Q-Learningpath']=[]
    alg={'Dijkstra':Dijkstra(e),'A*':AStar(e),'Q-Learning':q}[name]
    if alg is None: plot_world(e,size=size,rays=True); st.info('Önce Q-Learning eğit.')
    else: route_demo(e,k+name,alg,size)
    st.write('Lidar (m):',VirtualLidar(e,cell_size=size).read()); st.caption('Duvar değişiminde eski Q tablosu korunur; yeni rastgele haritada sıfırlanır. Elle düzenleme hedefi erişilemez yapabilir.')
    if st.button('Üç algoritmayı karşılaştır',key=k+'compare'):
        results=[]
        for label,a in [('Dijkstra',Dijkstra(e)),('A*',AStar(e)),('Q-Learning',q)]:
            if a is None: continue
            t=time.perf_counter(); p=a.find_path(e.start,e.goal); elapsed=(time.perf_counter()-t)*1000
            results.append({'Algoritma':label,'Başarı':bool(p),'Adım':len(p)-1 if p else None,'Metre':(len(p)-1)*size if p else None,'ms':elapsed})
        st.dataframe(results)

st.title('Kendi Kendine Öğrenen Otonom Labirent Ajanı')

tabs=st.tabs(['Giriş']+[f'Hafta {n:02d}' for n in range(1,11)]+['Tüm Çalışan Proje','Farklı Testler'])
with tabs[0]: introduction()
for n in range(1,11):
    with tabs[n]: lesson(n)
with tabs[11]: full_project()
with tabs[12]: tests()
