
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
    import math
    st.header('Bütünleşik robot simülasyonu')
    st.caption('Tek labirent: rota, öğrenme, sensör ölçümü, engel olasılığı, konum kestirimi ve hız kontrolü.')
    k='integrated_'
    e=st.session_state.setdefault(k+'env',MazeEnvironment())
    s=st.session_state.setdefault(k+'state',dict(running=False,next_at=0.,path=[],history=[],attempts=0,collisions=0,elapsed=0.,status='Hazır'))
    mode=st.radio('Robotun karar verme yöntemi',['Rota planlama — Harita tabanlı','Pekiştirmeli öğrenme — Deneyim tabanlı'],index=1,key=k+'mode')
    learning=mode.startswith('Pekiştirmeli')
    c1,c2,c3=st.columns(3)
    if learning:
        algorithm='Q-Learning'
        c1.markdown('**Q-Learning**')
        c1.caption('Ödül ve cezalardan hareket politikası öğrenilir. Testte Q tablosu sabittir.')
        episodes=c1.number_input('Eğitim turu (episode)',100,10000,1000,100,key=k+'episodes',help='Her tur başlangıçtan hedefe ulaşma denemesidir; en fazla 200 hareket.')
    else:
        algorithm=c1.selectbox('Rota planlama algoritması',['A*','Dijkstra'],key=k+'planner',help='Bilinen haritadan rota hesaplanır; eğitim ve Q tablosu gerekmez.')
        c1.caption('Mevcut haritadan rota hesaplanır. Eğitim yapılmaz.')
    sigma=c2.slider('Lidar gürültüsü σ (m)',0.,1.,.2,key=k+'sigma',help='Gauss ile mesafe ölçümüne eklenen hatanın standart sapması.')
    prior=c2.slider('Önsel engel olasılığı',.01,.99,.30,key=k+'prior',help='Sensör okunmadan önceki engel tahmini; her adımda aynı önsel kullanılır.')
    r=c3.slider('Konum ölçüm gürültüsü σ (m)',.1,2.,.5,key=k+'r',help='Yapay konum sensörünün hata düzeyi; Lidar mesafesinden ayrıdır.')
    q=c3.slider('Hareket modeli belirsizliği σ (m)',.01,1.,.2,key=k+'q',help='Kalman hareket tahminine eklenen belirsizlik.')
    method=c1.selectbox('Hız yöntemi',['Sugeno','Mamdani'],key=k+'method',help='Mesafeden hız üretir; referans hızlar 0,2 / 0,6 / 1 m/s.')
    st.caption('Hücre: 1 m. Engel uyarı eşiği: 1 m. Güvenlik duruşu: gerçek ileri mesafe ≤ 0,5 m. Bayes ve Kalman izleme amaçlıdır; rota kararına geri beslenmez. Hız, ideal ileri Lidar mesafesinden hesaplanır.')
    def reset():
        e.reset(); s.update(running=False,next_at=0.,path=[],history=[],attempts=0,collisions=0,elapsed=0.,status='Hazır',x=np.array(e.start,dtype=float),P=np.ones(2),travel=[e.start])
    if 'travel' not in s or s.get('algorithm')!=algorithm:
        reset(); s['algorithm']=algorithm
    a,c=st.columns(2)
    if learning and a.button('Q-Learning eğit / yeniden eğit',key=k+'train'):
        learner=st.session_state.get(k+'learner') or QLearning(e); learner.env=e
        with st.spinner('Q tablosu öğreniliyor…'): learner.train(int(episodes))
        st.session_state[k+'learner']=learner; reset(); s['status']='Eğitim tamamlandı'
    if c.button('Öğrenilen rotayı göster' if learning else 'Rotayı hesapla',key=k+'plan',disabled=learning and st.session_state.get(k+'learner') is None):
        reset(); learner=st.session_state.get(k+'learner'); planner=learner if learning else AStar(e) if algorithm=='A*' else Dijkstra(e)
        s['path']=planner.find_path(e.start,e.goal) if planner else []
        s['status']='Rota hazır' if s['path'] else ('Geçerli rota yok; Q politikası yine sınanabilir.' if learning else 'Geçerli rota bulunamadı.')
    learner=st.session_state.get(k+'learner')
    def action():
        if e.is_goal():return None
        if algorithm=='Q-Learning':
            return learner.actions[int(np.argmax(learner.q[e.position]))] if learner is not None else None
        p=(AStar(e) if algorithm=='A*' else Dijkstra(e)).find_path(e.position,e.goal)
        if len(p)<2:return None
        return MazeAgent(e).get_action(p[1])
    def measure():
        direction=action(); pos=np.array(e.position,dtype=float); rng=np.random.default_rng(42+s['attempts']); dist=VirtualLidar(e).read()[direction] if direction else None
        raw=dist+rng.normal(0,sigma) if dist is not None else None
        def prob(d):return float(d<=1) if sigma==0 else .5*(1+math.erf((1-d)/(sigma*math.sqrt(2))))
        alarm=raw<=1 if raw is not None else None; a,b=prob(.5),prob(1.5)
        if alarm is False:a,b=1-a,1-b
        den=prior*a+(1-prior)*b; posterior=prior*a/den if den and alarm is not None else None
        z=pos+rng.normal(0,r,2); pred=s['x'].copy(); P=s['P']; gain=P/(P+r*r); estimate=pred+gain*(z-pred)
        speed=safe_speed(dist,method) if dist is not None else 0.
        return dict(direction=direction,dist=dist,raw=raw,alarm=alarm,posterior=posterior,z=z,pred=pred,estimate=estimate,gain=gain,speed=float(speed))
    def step():
        m=measure(); direction=m['direction']; s['x']=m['estimate']; s['P']=(1-m['gain'])*s['P']
        if direction is None: s.update(running=False,status='Hedefe ulaşıldı' if e.is_goal() else 'Önce eğitim yapın veya rota bulunamadı'); return
        s['attempts']+=1; old=e.position
        if m['speed']<=0:
            s['collisions']+=1; s.update(running=False,status='Güvenlik duruşu: eski politika engel yönünü seçti. Yeniden eğitim yapabilirsiniz.')
        else:
            moved=e.move(direction); s['collisions']+=int(not moved); s['elapsed']+=1/m['speed'] if moved else 0
            s['x']=s['x']+np.array(e.position)-np.array(old); s['P']=s['P']+q*q
        s['travel'].append(e.position); s['history'].append(m)
        if e.is_goal():s.update(running=False,status='Hedefe ulaşıldı')
        elif s['attempts']>=200:s.update(running=False,status='200 deneme sınırı')
        s['next_at']=time.monotonic()+min(5.,1/max(m['speed'],.2))
    def player():
        a,b,c,d=st.columns(4)
        if a.button('Başlat / Devam',key=k+'start',disabled=s['running'] or e.is_goal() or (learning and learner is None)):s.update(running=True,next_at=time.monotonic(),status='Hareket ediyor')
        if b.button('Duraklat',key=k+'pause'):s.update(running=False,status='Duraklatıldı')
        if c.button('Sıfırla',key=k+'reset'):reset()
        if d.button('Sonraki adım',key=k+'next',disabled=s['running'] or e.is_goal() or (learning and learner is None)):step()
        if s['running'] and time.monotonic()>=s['next_at']:step()
        m=measure(); left,right=st.columns([3,2]); fig,ax=plt.subplots(figsize=(7,6)); ax.imshow((np.array(e.maze)==1).astype(int),cmap='Greys',vmin=0,vmax=1)
        route=s['path']
        if not route and algorithm=='Q-Learning' and learner is not None:route=learner.find_path(e.start,e.goal)
        if not route and not learning:route=(AStar(e) if algorithm=='A*' else Dijkstra(e)).find_path(e.start,e.goal)
        if route:ax.plot([p[1] for p in route],[p[0] for p in route],':',color='royalblue',label='Öğrenilen rota' if learning else 'Planlanan rota')
        ax.plot([p[1] for p in s['travel']],[p[0] for p in s['travel']],color='royalblue',lw=3,label='İzlenen rota')
        rr,cc=e.position
        if m['direction']:
            dr,dc=e.actions[m['direction']]; ax.plot([cc,cc+dc*m['dist']],[rr,rr+dr*m['dist']],color='green',lw=3,label='Gerçek Lidar'); ax.plot([cc,cc+dc*max(0,m['raw'])],[rr,rr+dr*max(0,m['raw'])],'--',color='darkorange',label='Ham Lidar')
        for p,color,marker,label in [(m['z'],'firebrick','x','Ham konum'),(m['pred'],'darkorange','D','Hareket tahmini'),(m['estimate'],'seagreen','^','Kalman')]:ax.scatter(p[1],p[0],c=color,marker=marker,s=85,label=label,zorder=5)
        ax.scatter(cc,rr,c='royalblue',s=150,label='Robot',zorder=6); ax.scatter(e.goal[1],e.goal[0],c='green',marker='s',s=100,label='Hedef'); ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_xticks(np.arange(-.5,e.cols,1),minor=True); ax.set_yticks(np.arange(-.5,e.rows,1),minor=True); ax.grid(which='minor',alpha=.4); ax.set_xlim(-.5,e.cols-.5); ax.set_ylim(e.rows-.5,-.5); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2,fontsize=8); fig.tight_layout(); left.pyplot(fig); plt.close(fig)
        with right:
            st.write('**'+s['status']+'**'); st.write(f'Konum: {e.position} | Deneme: {s["attempts"]} | Engel / duruş: {s["collisions"]}')
            st.write(f'Yön: {DIR_TR.get(m["direction"],"—")} | Hız: {m["speed"]:.3f} m/s | Süre: {s["elapsed"]:.2f} s')
            if m['dist'] is not None:
                st.write(f'Lidar: {m["dist"]:.3f} m → Gauss ölçümü: {m["raw"]:.3f} m'); st.write(f'Uyarı: {"Var" if m["alarm"] else "Yok"} | Bayes: %{prior*100:.1f} → '+(f'%{m["posterior"]*100:.1f}' if m['posterior'] is not None else 'tanımsız'))
                st.write(f'Yakın / orta / uzak üyelikleri: '+ ' / '.join(f'{v:.2f}' for v in memberships(m['dist'])))
            st.write('Kalman konumu: '+str(tuple(np.round(m['estimate'],3)))+' | Kazanç: '+str(tuple(np.round(m['gain'],3))))
            if algorithm=='Q-Learning' and learner is not None:st.table([{'Yön':DIR_TR.get(a,a),'Q':round(float(v),3)} for a,v in zip(learner.actions,learner.q[e.position])])
    fragment=getattr(st,'fragment',None) or getattr(st,'experimental_fragment',None)
    if fragment:fragment(run_every=.25)(player)()
    else: s['running']=False; st.caption('Otomatik oynatma için Streamlit 1.37+ gerekir.'); player()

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
            if not e.is_goal():
                old=e.position; dr,dc=e.actions[a]; target=(old[0]+dr,old[1]+dc)
                moved=e.move(a)
                st.session_state[k+'manual_result']=(old,target,moved,e.position)
    if cols[4].button('Sıfırla',key=k+'reset'):
        e.reset(); st.session_state.pop(k+'manual_result',None)
    result=st.session_state.get(k+'manual_result')
    if result:
        old,target,moved,new=result
        st.write(f'Komut: {old} → {target} | Son konum: {new}')
        if moved: st.success('Ortam hareketi kabul etti.')
        else: st.warning('Ortam hareketi reddetti: '+('Labirent sınırı' if not (0<=target[0]<e.rows and 0<=target[1]<e.cols) else 'Duvar')+'. Bu kontrol sensör ölçümü değildir.')

def route_demo(e,k,algorithm,size=1.):
    delay=st.slider('Animasyon gecikmesi',0.05,1.,0.2,key=k+'delay')
    c1,c2=st.columns(2)
    calc=c1.button('Rotayı hesapla',key=k+'calc',use_container_width=True)
    run=c2.button('Robotu çalıştır',key=k+'run',use_container_width=True)
    slot=st.empty(); path=st.session_state.get(k+'path',[])
    if calc:
        path=algorithm.find_path(e.position,e.goal); st.session_state[k+'path']=path
        if not path: st.warning('Geçerli rota bulunamadı. Q-Learning için önce eğitim gerekir.')
    if run:
        e.reset(); path=algorithm.find_path(e.start,e.goal); st.session_state[k+'path']=path
        for target in path[1:]:
            if not MazeAgent(e).move_to(target): break
            plot_world(e,path,size,True,slot); time.sleep(delay)
        if not path: st.warning('Geçerli rota bulunamadı.')
    plot_world(e,path,size,True,slot)
    if path: st.write(f'Rota: {len(path)-1} adım / {(len(path)-1)*size:g} m',path)
    if e.is_goal(): st.success('Hedefe ulaşıldı.')

WEEKS = [('Ajan, matris ve vektör', 'Robotu ve ortamı temsil etmek.', 'Ajan: hedefe ulaşan yazılım robotu. Matris: 0 açık, 1 duvar, 2 başlangıç, 3 hedef. Vektör: (satır, sütun) ve hareket farkı.', 'Robotun konumu satır ve sütun olarak saklanır; ok tuşu ilgili koordinatı bir artırır veya azaltır. Algı sensörlerden, karar algoritmalardan, eylem move() fonksiyonundan gelir.', 'Ayrık hareket: hücre hücre ilerleme; bizim modelimiz. Sürekli kinematik: konum ve açının zamanla değişimi. Jacobian: hareket değişiminin konum/hıza etkisini veren türev matrisi. İkisi de gereksiz; konumu vektör toplamasıyla buluyoruz.', 'Sağ hareket: (0,0)+(0,1)=(0,1). Duvara hareket reddedilir.'), ('Sanal sensörler', 'Komşu engelleri algılamak.', 'İkili sensör: dört yönde 0 açık, 1 engel veya sınır.', 'Ölçüm modeli z=h(x)+v: x gerçek durum, h sensör modeli, z ölçüm, v hata. İdeal sanal sensörde v=0; komşu hücre doğrudan kontrol edilir.', 'Kamera görüntü, radar radyo dalgasıyla mesafe/hız, GPS uyduyla konum, IMU ivme ve açısal hız ölçer. Bunlar modellenmedi: harita ve konum kesin, dört komşunun engel bilgisi yeterli.', 'Başlangıçta yalnız sağ açık. Robot hareket edince dört değer değişir.'), ('Sanal Lidar', 'Engelin uzaklığını ölçmek.', 'Lidar engel uzaklığını ölçer. Bizim simülasyonumuz dört yönde hücre sayar.', 'Mesafe denklemi d=(k−0,5)L: k engelin kaç hücre ötede olduğu, L hücre kenarıdır. Yarım hücre çıkarılır çünkü ölçüm merkezden duvar yüzeyine yapılır.', 'ToF ışığın gidiş-dönüş süresinden mesafe bulur. Rotasyon yön değişimidir; 360° tarama tüm açıları ölçer. Gerçek lazer ve sürekli açı yok: dört sabit yön ve hücre sayımı yeterli.', 'Komşu duvar 1 m hücrede 0,5 m; 2 m hücrede 1 m. Kırmızı çizgi uzadıkça engel uzaklaşır.'), ('Dijkstra', 'Bilinen haritada en kısa rotayı bulmak.', 'Graf: açık hücre düğüm, komşuluk kenar, her hareket maliyeti 1. Dijkstra en düşük birikmiş maliyeti önce inceler.', 'Maliyet güncellemesi d(v)=min(d(v), d(u)+w): u mevcut, v komşu düğüm, w hareket maliyeti. Daha ucuz yol bulunursa kayıt güncellenir.', 'BFS (genişlik öncelikli arama) katman katman ilerler; eşit maliyette en kısa yolu bulur. Dijkstra seçildi: farklı negatif olmayan hareket maliyetlerine de genişletilebilir.', 'Kesikli çizgi rota; orijinal haritada 8 hareket. Düğüm sayısı robotun hareket sayısı değildir.'), ('A*', 'Hedefe yönelik arama ile gereksiz incelemeyi azaltmak.', 'f=g+h: g şimdiye kadarki maliyet, h kalan maliyet tahmini. Manhattan = satır ve sütun farklarının mutlak toplamı.', 'A* öncelik denklemi f=g+h: g kat edilen maliyet, h hedefe kalan tahmin. En küçük f önce incelenir; böylece hedefe yönelik arama yapılır.', 'Öklid iki nokta arasındaki düz çizgi mesafesidir. Manhattan yatay ve düşey farkların toplamıdır. Çapraz hareket olmadığı için Manhattan daha sıkı bir alt sınır sağlar.', 'Aynı 8 adım; örnek 17 yerine 9 düğüm. Daha az düğüm her zaman daha kısa süre demek değildir.'), ('Q-Learning', 'Deneyimden hareket politikası öğrenmek.', 'Episode: başlangıçtan hedefe veya 200 hareket denemesi sınırına kadar bir eğitim turu. Q-table: her konum ve yön için beklenen ödül değeri.', 'Ödül tasarımı: hedef +100 ulaşmayı teşvik eder; engel −10 geçersiz hareketi caydırır; adım −1 gereksiz dolaşmayı azaltır. Bunlar seçilmiş deney değerleridir.', 'Q değeri beklenen toplam indirgenmiş ödüldür. Eğitimden sonra en yüksek Q değerli yön seçilir; çünkü öğrenilen politikaya göre en avantajlı harekettir. A* ise haritadan rota hesaplar, öğrenmez.', 'Ödül artışı, deneme sayısı azalması ve son 100 turun başarısı birlikte okunur. Q değeri olasılık değildir.'), ('Gauss ve Bayes', 'Sensör belirsizliğini ayrı deneyde incelemek.', 'Gauss: ölçüm hatasını ortalama ve standart sapma (σ) ile modelleyen dağılım. Bayes: yeni kanıtla önceki olasılığı günceller.', 'Bayes teoremi P(A|B)=P(B|A)P(A)/P(B): A engel, B sensör uyarısı. Önceki engel olasılığını uyarının güvenilirliğine göre günceller.', 'Deterministik: aynı durum ve eylem aynı sonucu verir. Ana labirent böyle çalışır; Gauss ve Bayes yalnız belirsizlik deneyinde kullanılır. Gauss her hata türünü temsil etmez.', 'σ büyürse ölçümler daha çok saçılır. Önsel %30, doğru uyarı %90, yanlış uyarı %10 → uyarı sonrası %79,4 engel olasılığı.'), ('Kalman filtresi', 'Gürültülü ölçümden konum ve hız kestirmek.', 'Kalman: hareket modeliyle tahmin yapar, ölçümle düzeltir. RMSE: gerçek değerden sapmanın kareli ortalamasının karekökü.', 'Kalman kazancı K, tahmin ile ölçüm arasındaki düzeltmenin ağırlığını belirler. Ölçüm güvenilir olduğunda ölçüme daha fazla ağırlık verilir.', 'EKF, doğrusal olmayan hareket/ölçüm modelini yerel olarak doğrusallaştırır. SLAM, bilinmeyen haritayı oluştururken konumu kestirir. Koridor modeli doğrusal; ana harita ve konum biliniyor.', 'Gerçek çizgiye yakınlık ve düşük RMSE daha iyi kestirim demektir. Her gürültü ayarında iyileşme garanti değildir.'), ('Bulanık mantık', 'Mesafeye göre kademeli hız önerisi üretmek.', 'Üyelik: mesafenin yakın/orta/uzak kavramına uyumu (0–1). Mamdani birleşik üyelikten merkez; Sugeno ağırlıklı sayısal ortalama üretir.', 'Sugeno ağırlıklı ortalaması: hız = Σ(üyelik × kural hızı)/Σüyelik. Birden fazla aktif kuralın önerisini tek hızda birleştirir.', 'Keskin eşik tek sınırda aniden karar değiştirir. Bulanık mantık kademeli öneri verir. Sugeno sayısal çıktı, Mamdani üyelik kümeleriyle karşılaştırma sağlar; ana hareket kontrolüne bağlı değildir.', '1 m mesafede Sugeno 0,4 m/s. Mesafe arttıkça öneri genellikle artar; güvenlik eşiği ayrı uygulanır.'), ('Performans ve adaptasyon', 'Planlama ile öğrenmeyi aynı koşullarda karşılaştırmak.', 'Adım: hareket sayısı; düğüm: aramada incelenen hücre; seed: rastgelelik başlangıcı; başarı: hedefe erişim.', '10 eğitim farklı rastgele başlangıçlarla tekrarlanır; 100 süre ölçümünün medyanı uç değer etkisini azaltır. Bunlar deney tasarımı seçimleridir.', 'Medyan sıralı ölçümlerin ortasındaki değerdir; uç sürelerden daha az etkilenir. Seed rastgele deneyin başlangıç değeridir. Tek ölçüm yerine tekrar kullanılır; eğitim ve rota süreleri ayrıdır.', 'Yeni duvar sonrası Dijkstra/A* yeniden planlar; eski Q politikası başarısız olabilir. Yeniden eğitim otomatik adaptasyon değildir.')]
REASONS = [('Matris ve ayrık hareket seçildi.', 'Duvar kontrolü ve dört yönlü hareket için hücre koordinatları yeterlidir.', 'Sürekli kinematik konum ve açının zamanla değişimini, Jacobian ise hareket değişkenlerinin konum ve hıza etkisini modeller. Fiziksel motor ve eklem modeli olmadığı için kullanılmadı.'), ('Dört yönlü ikili sanal sensör seçildi.', 'Komşu hücrede engel olup olmadığını doğrudan göstermek yeterlidir.', 'Kamera görüntü, radar radyo dalgası, GPS konum, IMU ivme ve açısal hız bilgisi sağlar. Bu simülasyonda bunlara ihtiyaç yoktur.'), ('Dört yönlü sanal Lidar seçildi.', 'Engelin yalnız varlığını değil, robot merkezinden duvar yüzeyine uzaklığını gösterir.', 'Gerçek lazer uçuş süresi ve 360 derece tarama modellenmedi; robot dört sabit yönde hareket eder.'), ('Dijkstra seçildi.', 'Bilinen haritada başlangıçtan itibaren en düşük birikmiş maliyeti kullanarak optimal rota bulur.', 'BFS eşit maliyette aynı sonucu verebilir; Dijkstra farklı negatif olmayan maliyetlere genişletilebilir.'), ('A* ve Manhattan seçildi.', 'Birikmiş maliyete hedefe kalan tahmini ekleyerek aramayı hedefe yöneltir.', 'Öklid düz çizgi mesafesidir; çapraz hareket yokken Manhattan daha sıkı bir alt sınırdır. Dijkstra hedef tahmini kullanmaz.'), ('Q-Learning seçildi.', 'Robot ödül ve ceza deneyimlerinden hareket değerlerini öğrenir.', 'Dijkstra ve A* hazır haritadan rota hesaplar; eğitim veya öğrenilmiş politika üretmez.'), ('Gauss ve Bayes ayrı deneylerde seçildi.', 'Gauss ölçüm hatası üretir; Bayes sensör uyarısından sonra engel olasılığını günceller.', 'Ana navigasyonda konum ve duvarlar kesin bilindiği için olasılıksal karar kullanılmadı.'), ('Doğrusal Kalman filtresi seçildi.', 'Koridor deneyinde gürültülü ölçüm ile hareket tahminini birleştirir.', 'EKF doğrusal olmayan modeller içindir; SLAM bilinmeyen harita ve konumu birlikte kestirir. Bu deneyde gerekmez.'), ('Mamdani ve Sugeno seçildi.', 'Mesafeye göre kademeli hız önerileri üretip iki çıkarım yöntemini karşılaştırırız.', 'Tek keskin eşik ani karar değiştirir. Hız önerisi ana robot hareketine bağlanmadı.'), ('Tekrarlı karşılaştırma seçildi.', 'Farklı rastgele eğitimler ve süre medyanı tek ölçüme bağımlılığı azaltır.', 'Tek deneme genellenebilir sonuç vermez; eğitim süresi ile rota süresi ayrı tutulur.')]
FOLDERS = [('app.py', 'Streamlit ekranları, dersler ve deneyler'), ('environment.py', 'Matris, konum, duvar kontrolü ve hareket'), ('agent.py', 'Planlanan hücreye hareket komutu'), ('sensors.py / lidar.py', 'İkili engel ve mesafe algısı'), ('algorithms/dijkstra.py / astar.py', 'Haritadan rota planlama'), ('algorithms/qlearning.py', 'Ödül ile politika öğrenme'), ('noise.py / kalman.py / fuzzy.py', 'Bağımsız belirsizlik, kestirim ve hız deneyleri'), ('benchmark.py', 'Performans ve yeni engel deneyleri'), ('main.py / .venv', 'Terminal testi / Python sanal ortamı')]

def introduction():
    st.header('Kendi Kendine Öğrenen Otonom Labirent Ajanı')
    st.markdown('**Projenin amacı:** Manuel hareket eden bir yazılım robotuna aşamalı olarak çevreyi algılama, rota planlama, deneyimden öğrenme, belirsizlik altında kestirim, hız kontrolü ve yeniden eğitimle değişen ortama uyum yetenekleri kazandırmak.')
    st.write('Robotumuz fiziksel bir cihaz değil, iki boyutlu labirentte çalışan bir simülasyon ajanıdır. Dört yönde hareket eder; amacı duvarlara çarpmadan hedefe ulaşmaktır. Otonomluk, her hareket için kullanıcı komutu gerekmemesidir. Öğrenme ise deneyim sonucunda karar politikasının değişmesidir.')
    st.subheader('Otonom ajanın temel çalışma döngüsü')
    st.caption('Algılama → Karar verme → Eylem → Yeni durum → Tekrar algılama. Bunlar üç yasa değil, temel işlevsel aşamalardır.')
    c1,c2,c3=st.columns(3)
    with c1:
        st.markdown('### 1. Algılama')
        st.write('Robot çevresindeki engelleri ve uzaklıklarını ölçer. Gauss ölçüm hatasını modeller; Bayes engel olasılığını günceller; Kalman konumu kestirir.')
        st.code('VirtualSensor.read()\nVirtualLidar.read()',language='python')
    with c2:
        st.markdown('### 2. Karar verme')
        st.write('Dijkstra veya A* haritadan rota hesaplar. Q-Learning alternatif olarak deneyimden hareket politikası öğrenir. Sugeno veya Mamdani mesafeye göre hız hesaplar.')
        st.code('find_path(...)\nnp.argmax(Q)\nsafe_speed(...)',language='python')
    with c3:
        st.markdown('### 3. Eylem')
        st.write('Seçilen yönde hareket uygulanır. Ortam sınır ve duvar kontrolü yapar; geçerli hareket robotun konumunu değiştirir. Sonra döngü tekrar başlar.')
        st.code('MazeAgent.move_to(...)\nMazeEnvironment.move(...)',language='python')
    st.info('Örnek: Başlangıçta (0,0) konumundaki robot sağ tarafın açık olduğunu algılar. Seçilen karar yöntemi sağa gitmeyi belirlerse hareket uygulanır ve konum (0,1) olur. Bir sonraki adımda çevre yeniden değerlendirilir.')
    st.subheader('Planlama ile öğrenme arasındaki fark')
    st.table([{'Yöntem':'Dijkstra / A*','Karar kaynağı':'Bilinen harita ve hareket maliyeti','Eğitim':'Gerekmez'},{'Yöntem':'Q-Learning','Karar kaynağı':'Ödül ve cezalardan öğrenilen Q-Table','Eğitim':'Gerekir'}])
    st.caption('İki karar yöntemi alternatif olarak çalışır; hibrit algoritma kullanılmaz. Otonom karar vermek için öğrenme zorunlu değildir.')
    st.subheader('Robotun aşamalı gelişimi')
    stages=[('01','Ortam ve hareket','Manuel hareket, sınır ve duvar kontrolü'),('02','Sanal sensör','Komşu engelleri hareketten önce algılama'),('03','Lidar','Engel mesafesini ölçme'),('04','Dijkstra','Otonom rota planlama'),('05','A*','Hedef odaklı rota planlama'),('06','Q-Learning','Deneyimden hareket politikası öğrenme'),('07','Gauss ve Bayes','Ölçüm hatası ve engel olasılığı'),('08','Kalman','Gürültülü ölçümden konum kestirimi'),('09','Sugeno ve Mamdani','Mesafeye göre hız kontrolü'),('10','Adaptasyon','Yeni engel sonrası eski politika ve yeniden eğitim')]
    st.table([{'Hafta':h,'Yöntem':m,'Kazandırılan yetenek':y} for h,m,y in stages])
    st.subheader('Tüm çalışan proje ve farklı testler')
    st.write('Tüm Çalışan Proje sekmesinde tek labirent üzerinde rota veya öğrenilmiş politika, sensör ölçümleri, konum kestirimi ve hız kontrolü birlikte gösterilir. Farklı Testler sekmesinde labirent boyutu ve duvarlar değiştirilerek yöntemler sınanır.')
    st.warning('Modelin sınırları: Bayes ve Kalman çıktıları izleme amaçlıdır, rota kararına geri beslenmez. Hız kontrolü ideal Lidar mesafesini kullanır ve simülasyonun hareket süresini belirler. Fiziksel motor, gerçek lazer ve otomatik yeniden eğitim modellenmez.')
    st.subheader('Proje dosyaları ve görevleri')
    folders=[(f, 'Ölçüm gürültüsü, konum kestirimi ve hız kontrolü' if f=='noise.py / kalman.py / fuzzy.py' else d) for f,d in FOLDERS]
    st.table([{'Dosya / klasör':f,'Projede görevi':d} for f,d in folders])

def week_intro(n):
    # Açıklamalar development içinde tek yerde sunulur.
    pass

def trace_search(e, astar=False):
    import heapq
    def h(p):
        return sum(abs(a-b) for a,b in zip(p,e.goal)) if astar else 0
    start=e.start; costs={start:0}; parents={start:None}; queue=[(h(start),h(start),0,start)]; closed=set(); frames=[]
    while queue:
        _,_,g,p=heapq.heappop(queue)
        if g!=costs[p] or p in closed: continue
        closed.add(p); candidates=[]
        if p!=e.goal:
            for direction,(dr,dc) in e.actions.items():
                v=(p[0]+dr,p[1]+dc); ng=g+1
                if not e.is_valid(v):
                    candidates.append({'Konum':str(v),'g':None,'h':None,('f' if astar else 'Öncelik'):None,'Karar':'Duvar / sınır'}); continue
                improved=ng<costs.get(v,float('inf'))
                if improved:
                    costs[v]=ng; parents[v]=p; heapq.heappush(queue,(ng+h(v),h(v),ng,v))
                candidates.append({'Konum':str(v),'g':ng,'h':h(v),('f' if astar else 'Öncelik'):ng+h(v),'Karar':'Kuyruğa eklendi / güncellendi' if improved else 'Daha iyi veya eşit yol zaten var'})
        frontier=sorted((v for v in costs if v not in closed),key=lambda v:(costs[v]+h(v),h(v),costs[v],v))
        frames.append(dict(current=p,closed=set(closed),frontier=frontier,costs=dict(costs),parents=dict(parents),candidates=candidates))
        if p==e.goal:
            path=[]
            while p is not None: path.append(p); p=parents[p]
            return path[::-1],frames
    return [],frames


def draw_lidar(ax, e, exclude=None):
    r,c=e.position
    for a,d in VirtualLidar(e).read().items():
        if a==exclude: continue
        dr,dc=e.actions[a]
        ax.plot([c,c+dc*d],[r,r+dr*d],color='firebrick',ls='--',lw=1.4,alpha=.8)
        ax.text(c+dc*d*.65,r+dr*d*.65,f'{d:.1f} m',color='firebrick',fontsize=7,ha='center',va='bottom',bbox=dict(facecolor='white',alpha=.75,edgecolor='none',pad=1))
    ax.set_xlim(-.5,e.cols-.5); ax.set_ylim(e.rows-.5,-.5)


def search_plot(e, frame, path=(), travelled=(), slot=None, astar=False):
    fig,ax=plt.subplots(figsize=(6,5))
    ax.imshow((np.array(e.maze)==1).astype(int),cmap='Greys',vmin=0,vmax=1)
    for group,color,label in [(frame['closed'],'#facc15','İncelenen'),(frame['frontier'],'#fb923c','Bekleyen alternatif')]:
        for i,(r,c) in enumerate(group):
            ax.add_patch(plt.Rectangle((c-.46,r-.46),.92,.92,color=color,alpha=.55,label=label if i==0 else None))
    for (r,c),g in frame['costs'].items():
        h=abs(r-e.goal[0])+abs(c-e.goal[1])
        ax.text(c,r-.31,f'g={g}  h={h}' if astar else f'g={g}',fontsize=8,ha='center',zorder=10)
        if astar: ax.text(c,r+.32,f'f={g+h}',fontsize=9,ha='center',fontweight='bold',zorder=10)
    for route,color,style,label in [(path,'dodgerblue','--','Planlanan rota'),(travelled,'navy','-','Geçilen yol')]:
        if route: ax.plot([p[1] for p in route],[p[0] for p in route],color=color,linestyle=style,lw=2.5,label=label)
    r,c=frame['current']; ax.scatter(c,r,marker='s',facecolors='none',edgecolors='purple',s=300,label='Seçilen düğüm')
    r,c=e.goal; ax.scatter(c,r,c='green',marker='s',s=110,label='Hedef'); r,c=e.position; ax.scatter(c,r,c='dodgerblue',s=110,label='Robot')
    if travelled: draw_lidar(ax,e)
    ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_xticks(np.arange(-.5,e.cols,1),minor=True); ax.set_yticks(np.arange(-.5,e.rows,1),minor=True); ax.grid(which='minor',alpha=.4); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2,fontsize=8); fig.tight_layout()
    (slot if slot is not None else st).pyplot(fig); plt.close(fig)


def search_lesson(e,k,astar):
    name='A*' if astar else 'Dijkstra'
    st.info('Robot henüz öğrenmedi. Harita önceden biliniyor; algoritma rotayı hesaplar, robot yalnızca uygular. Arama adımı fiziksel hareket değildir.')
    st.write('Her açık hücre bir düğüm, komşu hücreler bağlantıdır. Hareket maliyeti 1. '+('A* en küçük f=g+h değerini, eşitlikte daha küçük h değerini seçer.' if astar else 'Dijkstra en küçük g (başlangıçtan birikmiş maliyet) değerini seçer.'))
    st.caption('Hedef seçilince arama durur; bütün haritayı keşfetmek veya haritalamak zorunda değildir.')
    path,frames=trace_search(e,astar)
    if not frames: return
    st.markdown('#### Arama kararlarını incele')
    c1,c2,c3=st.columns(3)
    calc=c1.button('Rotayı hesapla',key=k+'trace_calc'); animate=c2.button('Aramayı oynat',key=k+'trace_anim'); run=c3.button('Robotu çalıştır',key=k+'trace_run')
    delay=st.slider('Gösterim gecikmesi (s)',.1,1.,.3,key=k+'trace_delay')
    if calc or animate or run:
        e.reset(); st.session_state[k+'trace_travelled']=[]
        st.session_state[k+'trace_idx']=len(frames)
    idx=st.slider('Arama adımı',1,len(frames),1,key=k+'trace_idx') if len(frames)>1 else 1
    slot=st.empty(); explanation=st.empty()
    frame=frames[idx-1]
    if animate:
        for i,frame in enumerate(frames):
            search_plot(e,frame,slot=slot,astar=astar)
            explanation.write(f'Arama {i+1}: {frame["current"]} seçildi; bekleyen alternatif: {len(frame["frontier"])}'); time.sleep(delay)
    if run:
        travelled=[e.start]
        for target in path[1:]:
            if not MazeAgent(e).move_to(target): break
            travelled.append(target); search_plot(e,frames[-1],path,travelled,slot,astar=astar); time.sleep(delay)
        st.session_state[k+'trace_travelled']=travelled
    if idx==len(frames):
        search_plot(e,frame,path,st.session_state.get(k+'trace_travelled',[]),slot,astar=astar)
    else:
        original=e.position; e.position=e.start
        try: search_plot(e,frame,slot=slot,astar=astar)
        finally: e.position=original
    g=frame['costs'][frame['current']]; h=sum(abs(a-b) for a,b in zip(frame['current'],e.goal))
    explanation.write(f'Seçilen düğüm: {frame["current"]} | g={g}'+(f' | h={h} | f={g+h}' if astar else ''))
    st.caption(f'{name}: {len(frames)} düğüm incelendi; rota {len(path)-1} hareket.' if path else 'Hedefe rota bulunamadı.')
    st.caption('Komşuların aday maliyetleri aşağıda. Daha düşük maliyet bulunursa kayıt güncellenir; duvarlar elenir.')
    if frame['candidates']: st.table(frame['candidates'] if astar else [{k:v for k,v in row.items() if k!='h'} for row in frame['candidates']])
    if frame['frontier']:
        rows=[]
        for v in frame['frontier']:
            g=frame['costs'][v]; h=sum(abs(a-b) for a,b in zip(v,e.goal)) if astar else 0
            rows.append({'Konum':str(v),'g':g,'h':h,('f' if astar else 'Öncelik'):g+h,'Önceki konum':str(frame['parents'][v])})
        st.table(rows if astar else [{k:v for k,v in row.items() if k!='h'} for row in rows]); st.write('Bir sonraki seçim: '+str(frame['frontier'][0])+' — en düşük öncelik değerine sahip bekleyen düğüm.')
    else: st.caption('Bekleyen alternatif yok.')
    st.caption('Alternatifler arama kuyruğundaki gerçek adaylardır; bütün olası tam rotalar listelenmez.')
    if astar:
        rows=[]
        for label,flag in [('Dijkstra',False),('A*',True)]:
            p,f=trace_search(e,flag); rows.append({'Algoritma':label,'Adım':len(p)-1 if p else None,'İncelenen düğüm':len(f)})
        st.table(rows); st.caption('Adım robotun hareket sayısıdır; düğüm arama iş yüküdür. Aynı rota maliyetinde daha az düğüm hedefe yönelik aramanın avantajını gösterir.')


DIR_TR = {'up':'Yukarı','down':'Aşağı','left':'Sol','right':'Sağ'}

def live_training(e, episodes):
    # Same update and random choices as algorithms/qlearning.py; retain actual transitions.
    q=QLearning(e); logs=[]; original=e.position
    try:
        for ep in range(episodes):
            e.reset(); epsilon=max(.05,.995**ep); total=0; collisions=0; moves=[]
            for step in range(1,201):
                s=e.position; a=q.choose_action(s,epsilon); moved=e.move(q.actions[a]); nxt=e.position; done=e.is_goal()
                reward=100 if done else (-1 if moved else -10); old=float(q.q[s][a]); future=0. if done else float(q.q[nxt].max())
                new=old+q.alpha*(reward+q.gamma*future-old); q.q[s][a]=new; total+=reward; collisions+=int(not moved)
                moves.append({'step':step,'s':s,'a':q.actions[a],'next':nxt,'reward':reward,'total':total,'old':old,'future':future,'new':new,'moved':moved})
                if done: break
            q.history.append(dict(episode=ep+1,reward=total,steps=step,collisions=collisions,success=int(done),epsilon=epsilon)); logs.append(moves)
    finally: e.position=original
    return q,logs

def q_live(e,k):
    st.write('Robot hazır rota kullanmaz. Ödül ve cezalarla yön seçmeyi öğrenir. Her eğitim turunda başlangıca döner; Q tablosu korunur. Bir tur hedefte veya 200 denemede biter.')
    ep=st.number_input('Eğitim turu sayısı',1,5000,1000,key=k+'live_ep')
    if st.button('Eğit',key=k+'live_train'):
        with st.spinner('Robot öğreniyor...'):
            st.session_state[k+'live_result']=live_training(e,int(ep))
            for suffix in ['live_test_result','live_chosen','q_display']:
                st.session_state.pop(k+suffix,None)
    result=st.session_state.get(k+'live_result')
    if result is None:
        plot_world(e,rays=True); st.info('Önce eğit. Ardından robotun hareketlerini aynı labirentte izle.'); return
    q,logs=result; q.env=e
    chosen=st.number_input('İzlenecek eğitim turu',1,len(logs),1,key=k+'live_chosen') if len(logs)>1 else 1
    moves=logs[int(chosen)-1]
    step=st.slider('İzlenecek hareket',1,len(moves),1,key=k+'live_step_'+str(chosen)) if len(moves)>1 else 1
    c1,c2=st.columns(2)
    play=c1.button('Eğitim turunu oynat',key=k+'live_play')
    test=c2.button('Öğrenilen robotu çalıştır',key=k+'live_test')
    slot=st.empty(); detail=st.empty()
    def show(records,i,training=True):
        t=records[i-1]; fig,ax=plt.subplots(figsize=(6,5))
        ax.imshow((np.array(e.maze)==1).astype(int),cmap='Greys',vmin=0,vmax=1)
        path=[e.start]+[x['next'] for x in records[:i]]
        for x in records[:i]:
            r,c=x['next']
            if x['reward']==-1:
                ax.add_patch(plt.Rectangle((c-.46,r-.46),.92,.92,color='#2563eb',alpha=.25))
            elif x['reward']==-10:
                dr,dc=e.actions[x['a']]; r,c=x['s']; rr,cc=r+dr,c+dc
                if 0<=rr<e.rows and 0<=cc<e.cols:
                    ax.add_patch(plt.Rectangle((cc-.46,rr-.46),.92,.92,color='#dc2626',alpha=.8))
                    ax.text(cc,rr,'−10',color='white',ha='center',va='center',weight='bold')
                else:
                    ax.plot([c,c+dc*.48],[r,r+dr*.48],color='#dc2626',lw=4)
        ax.plot([p[1] for p in path],[p[0] for p in path],color='#2563eb',lw=2,alpha=.8)
        r,c=e.goal; ax.add_patch(plt.Rectangle((c-.46,r-.46),.92,.92,color='#16a34a')); ax.text(c,r,'+100',color='white',ha='center',va='center',weight='bold')
        r,c=t['next']; ax.scatter(c,r,s=240,color='#1d4ed8',edgecolors='white',zorder=5); ax.text(c,r,'R',color='white',ha='center',va='center',zorder=6)
        if t['reward']==-10:
            dr,dc=e.actions[t['a']]; ax.annotate('',xy=(c+dc*.47,r+dr*.47),xytext=(c,r),arrowprops=dict(arrowstyle='->',color='#dc2626',lw=3),zorder=7)
        original=e.position; e.position=t['next']
        try: draw_lidar(ax,e)
        finally: e.position=original
        ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_title(f"{'Eğitim' if training else 'Öğrenilen politika'} | Hareket {i} | Ödül {t['reward']:+d}")
        fig.tight_layout(); slot.pyplot(fig); plt.close(fig)
        msg=f"**{t['s']} → {DIR_TR[t['a']]} → {t['next']} | Ödül: {t['reward']:+d}**"
        if training: msg+=f"\n\nQ: {t['old']:.3f} + {q.alpha:g} × ({t['reward']} + {q.gamma:g} × {t['future']:.3f} − {t['old']:.3f}) = **{t['new']:.3f}**"
        else: msg+='\n\nEn yüksek Q değerli yön seçildi. Q tablosu değişmedi.'
        detail.markdown(msg)
    st.caption('🟢 +100 hedef · 🔴 −10 duvar/sınır (kırmızı ok: reddedilen yön) · 🔵 −1 normal hareket. Yeşil hücre hedefi gösterir; ödül yalnızca ulaşınca verilir.')
    if test:
        original=e.position; e.reset(); records=[]; seen={e.position}
        try:
            for i in range(200):
                s=e.position; a=int(np.argmax(q.q[s])); moved=e.move(q.actions[a]); nxt=e.position
                records.append(dict(s=s,a=q.actions[a],next=nxt,reward=100 if e.is_goal() else (-1 if moved else -10)))
                show(records,len(records),False); time.sleep(.15)
                if e.is_goal() or not moved or nxt in seen: break
                seen.add(nxt)
        finally: e.position=original
        st.session_state[k+'live_test_result']=records
        st.session_state[k+'q_display']=('test',int(chosen),int(step))
    elif play:
        for i in range(1,len(moves)+1): show(moves,i); time.sleep(.08)
        st.session_state[k+'q_display']=('play',int(chosen),int(step))
    else:
        mode=st.session_state.get(k+'q_display')
        if mode==('test',int(chosen),int(step)) and st.session_state.get(k+'live_test_result'):
            records=st.session_state[k+'live_test_result']; show(records,len(records),False)
        elif mode==('play',int(chosen),int(step)): show(moves,len(moves))
        else: show(moves,int(step))
    st.latex(r'Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max Q(s\prime,a\prime)-Q(s,a)]')
    st.caption('Eski Q, anlık ödül ve gelecekteki en iyi Q ile güncellenir. Eğitimden sonra en yüksek Q değerli yön seçilir; yeniden öğrenme yapılmaz.')
    with st.expander('Eğitim turunun Q güncellemeleri'):
        st.dataframe([{'Deneme':t['step'],'Konum':str(t['s']),'Yön':DIR_TR[t['a']],'Ödül':t['reward'],'Eski Q':round(t['old'],3),'Yeni Q':round(t['new'],3)} for t in moves])
    with st.expander('Son Q tablosu',expanded=True):
        st.dataframe([{'Konum':str((r,c)),**{DIR_TR[a]:round(float(q.q[r,c,i]),3) for i,a in enumerate(q.actions)}} for r in range(e.rows) for c in range(e.cols) if e.is_valid((r,c))])
        st.caption('Her konumun dört yön değeri eğitim sonunda saklanır. Robot testte bu tablodan en yüksek Q değerini seçer.')

def route_positions(e):
    return AStar(e).find_path(e.start,e.goal)

def bayes_live(e,k):
    import math
    st.markdown('**Tek Lidar, iki yöntem:** Gauss ölçüm hatasını taklit eder. Bayes aynı hatalı mesafeden üretilen uyarının ardından komşu hücrede engel bulunma olasılığını hesaplar. İkinci sensör yok.')
    st.caption('1 m hücrede komşu engel 0,5 m uzaklıktadır; açık komşuda mesafe en az 1,5 m olur. Bu deneyde ham ölçüm 1 m veya altındaysa uyarı üretilir.')
    c1,c2=st.columns(2)
    sigma=c1.slider('Lidar hata düzeyi σ (m)',0.,1.,.2,key=k+'live_sigma')
    p=c2.slider('Önsel engel olasılığı',.01,.99,.30,key=k+'live_prior',help='Ölçüm gelmeden önce komşu hücrede engel olma tahmini.')
    c1.caption('σ ölçüm hatasının standart sapmasıdır. 0 m: hatasız ölçüm. Artarsa ölçüm belirsizliği artar; her ölçümün hatası σ kadar olmak zorunda değildir.')
    c2.caption(f'Önsel: %{100*p:.1f}. Henüz sensör uyarısını görmeden kabul ettiğimiz engel olasılığıdır. Sonsal ise uyarıdan sonra Bayes ile hesaplanır.')
    st.caption('Robotu duraklatıp bu iki ayarı değiştirerek aynı konumda sonuçları karşılaştırabilirsin. Her yönde aynı başlangıç önseli kullanılır.')
    # Calibration model: adjacent wall at .5 m, nearest open case at 1.5 m.
    def alarm_probability(distance):
        return float(distance<=1.) if sigma==0 else .5*(1+math.erf((1.-distance)/(sigma*math.sqrt(2))))
    d=alarm_probability(.5); f=alarm_probability(1.5)
    st.write(f'Bu hata düzeyinde modelin doğru uyarı olasılığı %{100*d:.2f}, yanlış uyarı olasılığı %{100*f:.2f}.')
    st.caption('Bu oranlar ayrı ayar değildir: Gauss dağılımından hesaplanır. Kalibrasyon örneği engel için 0,5 m, açık komşu için en yakın olası engel 1,5 m kabul eder. Daha uzak açık hücrelerde yanlış uyarı olasılığı daha düşüktür.')
    path=route_positions(e)
    if not path: st.warning('Rota bulunamadı.'); return
    directions=list(e.actions)
    rng=np.random.default_rng(42); errors=rng.normal(0,sigma,(len(path),len(directions))); rows=[]
    for i,pos in enumerate(path):
        e.position=pos; readings=VirtualLidar(e).read(); measurements=[]
        for j,direction in enumerate(directions):
            truth=readings[direction]; blocked=truth<=.5; raw=truth+errors[i,j]; alarm=bool(raw<=1.)
            a,b=(d,f) if alarm else (1-d,1-f); den=p*a+(1-p)*b; post=p*a/den if den else None
            measurements.append({'Yön':DIR_TR[direction],'Gerçek mesafe':round(truth,3),'Ham ölçüm':round(raw,3),'Gerçek engel':bool(blocked),'Uyarı':alarm,'Sonuç':('Doğru uyarı' if blocked else 'Yanlış uyarı') if alarm else ('Kaçırılan engel' if blocked else 'Doğru açık'),'Önsel (%)':round(100*p,2),'Sonsal (%)':round(100*post,2) if post is not None else None})
        rows.append(measurements)
    def show(i,slot,info):
        e.position=path[i]; r,c=e.position; readings=VirtualLidar(e).read()
        fig,ax=plt.subplots(figsize=(7,5)); ax.imshow((np.array(e.maze)==1).astype(int),cmap='Greys',vmin=0,vmax=1)
        ax.plot([v[1] for v in path[:i+1]],[v[0] for v in path[:i+1]],color='royalblue',lw=2,alpha=.5)
        for j,direction in enumerate(directions):
            dr,dc=e.actions[direction]; truth=readings[direction]; raw=truth+errors[i,j]
            ax.plot([c,c+dc*truth],[r,r+dr*truth],color='green',lw=4,label='Gerçek mesafe' if j==0 else None)
            ax.plot([c,c+dc*max(0,raw)],[r,r+dr*max(0,raw)],color='darkorange',lw=2,ls='--',marker='.',label='Ham Lidar ölçümü' if j==0 else None)
        ax.scatter(c,r,c='royalblue',s=150,zorder=5); ax.scatter(e.goal[1],e.goal[0],c='green',marker='s',s=100)
        ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_xlim(-.5,e.cols-.5); ax.set_ylim(e.rows-.5,-.5)
        ax.set_xticks(np.arange(-.5,e.cols,1),minor=True); ax.set_yticks(np.arange(-.5,e.rows,1),minor=True); ax.grid(which='minor',alpha=.4)
        ax.set_title(f'Adım {i} | Dört yönlü Lidar',fontsize=10)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),fontsize=9); fig.tight_layout(); slot.pyplot(fig); plt.close(fig)
        with info.container():
            st.markdown(f'**Adım {i} / {len(path)-1} · Konum {path[i]}**')
            st.markdown(f'Her yön için önsel: **%{100*p:.1f}**')
            st.dataframe(rows[i],use_container_width=True,hide_index=True)
            st.markdown('**Bu konumda önsel → sonsal**')
            for item in rows[i]:
                posterior=item['Sonsal (%)']
                alarm=item['Uyarı']; a,b=(d,f) if alarm else (1-d,1-f)
                evidence='Uyarı var' if alarm else 'Uyarı yok'
                if posterior is None:
                    st.write(f"{item['Yön']}: {evidence}; bu gözlem modelde mümkün değil, sonsal tanımsız.")
                    continue
                change='arttı' if posterior>100*p+.005 else 'azaldı' if posterior<100*p-.005 else 'değişmedi'
                st.markdown(f"**{item['Yön']} — {evidence}:** %{100*p:.2f} → %{posterior:.2f} (olasılık {change})")
                st.caption(f'Bayes: ({p:.4f} × {a:.4f}) / ({p:.4f} × {a:.4f} + {1-p:.4f} × {b:.4f}) = %{posterior:.2f}. İlk çarpan engel önseli, ikinci çarpan gözlemin engel varken olasılığıdır; payda gözlemin toplam olasılığıdır.')
            st.markdown('**JSON ölçüm ayrıntıları**')
            st.json({'Adım':i,'Konum':str(path[i]),'Önsel (%)':round(100*p,2),'Ölçümler':rows[i]},expanded=True)
            st.caption('Her yönün uyarısı ve posterior olasılığı bağımsız hesaplanır. Ham ölçüm 1 m veya altındaysa uyarı oluşur. Negatif ölçüm yalnızca çizimde sıfıra kırpılır.')
    state_key=k+'bayes_player'
    if state_key not in st.session_state:
        st.session_state[state_key]={'index':0,'running':False,'next_at':0.}
    state=st.session_state[state_key]
    state['index']=min(state['index'],len(path)-1)
    settings=(sigma,p)
    if state.get('settings') != settings:
        state['running']=False
        state['settings']=settings
    interval=st.slider('Hareket süresi (saniye / adım)',.5,3.,1.,.5,key=k+'bayes_interval')
    fragment=getattr(st,'fragment',None) or getattr(st,'experimental_fragment',None)
    # Controls and display slots live outside the timed fragment.
    # Only an actual movement replaces the two display slots.
    def start():
        if fragment is not None and state['index'] < len(path)-1:
            state.update(running=True,next_at=time.monotonic()+interval)
    def pause():
        state['running']=False
    def reset():
        state.update(index=0,running=False,next_at=0.)
    def next_step():
        if not state['running']:
            state['index']=min(state['index']+1,len(path)-1)
    c1,c2,c3,c4=st.columns(4)
    c1.button('▶ Başlat / Devam et',key=k+'bayes_start',on_click=start,disabled=fragment is None)
    c2.button('⏸ Duraklat',key=k+'bayes_pause',on_click=pause)
    c3.button('↺ Sıfırla',key=k+'bayes_reset',on_click=reset)
    c4.button('Sonraki adım',key=k+'bayes_next',on_click=next_step)
    maze_col,info_col=st.columns([1,1],gap='medium')
    with maze_col:
        status_slot=st.empty()
        maze_slot=st.empty()
    with info_col:
        st.markdown('**Anlık sensör ve Bayes bilgileri**')
        info_slot=st.empty()
    def render_step():
        i=state['index']
        status_slot.markdown(f"**Adım {i} / {len(path)-1}** — "+('Hareket ediyor' if state['running'] else 'Hedefe ulaştı' if i==len(path)-1 else 'Duraklatıldı / hazır'))
        show(i,maze_slot,info_slot)
    render_step()
    def tick():
        if not state['running'] or time.monotonic()<state['next_at']:
            return
        state['index']=min(state['index']+1,len(path)-1)
        state['next_at']=time.monotonic()+interval
        if state['index']==len(path)-1:
            state['running']=False
        render_step()
    if fragment is not None and state['running']:
        fragment(run_every=interval)(tick)()
    elif fragment is None:
        st.caption('Otomatik oynatma için Streamlit 1.37+ gerekir. Sonraki adım kullanılabilir.')
    st.info('Gauss hata üretir, Bayes uyarının güvenilirliğini hesaplar. Gerçek mesafe ve engel yalnızca simülasyonun doğrulama bilgisidir. Her konumda aynı önsel kullanılır; rota A* ile sabittir, Bayes henüz hareket kararını değiştirmez.')

def kalman_live(e,k):
    st.markdown('**Amaç:** Robotun hareket komutundan beklediği konum ile gürültülü konum ölçümünü birleştirerek daha güvenilir bir konum kestirimi üretmek.')
    c1,c2=st.columns(2)
    r=c1.slider('Konum ölçüm gürültüsü σ (m)',.1,2.,.5,key=k+'live_r',help='Artarsa sensöre daha az güvenilir.')
    q=c2.slider('Hareket modeli belirsizliği σ (m)',.01,1.,.2,key=k+'live_q',help='Artarsa hareket tahminine daha az güvenilir.')
    path=route_positions(e)
    if not path: st.warning('Rota bulunamadı.'); return
    truth=np.array(path,dtype=float); z=truth+np.random.default_rng(42).normal(0,r,truth.shape)
    x=truth[0].copy(); P=np.ones(2); estimates=[]; gains=[]; predictions=[]; variances=[]
    for i in range(len(path)):
        if i: x=x+truth[i]-truth[i-1]; P=P+q*q
        predictions.append(x.copy()); variances.append(P.copy()); K=P/(P+r*r); x=x+K*(z[i]-x); P=(1-K)*P; estimates.append(x.copy()); gains.append(K.copy())
    estimates=np.array(estimates); predictions=np.array(predictions)
    raw=np.linalg.norm(z-truth,axis=1); filtered=np.linalg.norm(estimates-truth,axis=1)
    state=st.session_state.setdefault(k+'kalman_player',{'index':0,'running':False,'next_at':0.})
    state['index']=min(state['index'],len(path)-1)
    interval=st.slider('Hareket süresi (saniye / adım)',.5,3.,1.,.5,key=k+'kalman_interval')
    def show(i):
        e.position=path[i]; fig,ax=plt.subplots(figsize=(7,5)); ax.imshow((np.array(e.maze)==1).astype(int),cmap='Greys',vmin=0,vmax=1)
        ax.plot(truth[:,1],truth[:,0],color='royalblue',ls=':',alpha=.3,label='Planlanan rota')
        for arr,color,marker,label,style in [(truth,'royalblue','o','Gerçek konum','-'),(z,'firebrick','x','Ham ölçüm','--'),(predictions,'darkorange','D','Hareket tahmini',':'),(estimates,'seagreen','^','Kalman kestirimi','-')]:
            ax.plot(arr[:i+1,1],arr[:i+1,0],color=color,marker=marker,ls=style,lw=2,ms=4,label=label)
            ax.scatter(arr[i,1],arr[i,0],color=color,marker=marker,s=85,zorder=6)
        ax.scatter(e.goal[1],e.goal[0],marker='s',facecolors='none',edgecolors='green',s=180,lw=2,label='Hedef')
        allpts=np.vstack([truth,z,predictions,estimates]); ax.set_xlim(min(-.5,allpts[:,1].min()-.2),max(e.cols-.5,allpts[:,1].max()+.2)); ax.set_ylim(max(e.rows-.5,allpts[:,0].max()+.2),min(-.5,allpts[:,0].min()-.2))
        draw_lidar(ax,e)
        ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_xticks(np.arange(-.5,e.cols,1),minor=True); ax.set_yticks(np.arange(-.5,e.rows,1),minor=True); ax.grid(which='minor',alpha=.35); ax.set_xlabel('Sütun (m)'); ax.set_ylabel('Satır (m)'); ax.set_title(f'Adım {i} / {len(path)-1}'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2,fontsize=8); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.table([{'Bilgi':label,'Konum (satır, sütun) m':f'({v[0]:.3f}, {v[1]:.3f})','Anlamı':desc} for label,v,desc in [('Gerçek',truth[i],'Simülasyonun doğru konumu'),('Ham ölçüm',z[i],'Sensörün hatalı konum bilgisi'),('Hareket tahmini',predictions[i],'Ölçüm gelmeden beklenen konum'),('Kalman',estimates[i],'Ölçümle düzeltilmiş tahmin')]])
        a,b=st.columns(2); a.metric('Bu adımda ham hata',f'{raw[i]:.3f} m'); b.metric('Bu adımda Kalman hatası',f'{filtered[i]:.3f} m')
        K=float(gains[i][0]); st.write(f'**Kalman kazancı: {K:.3f}** — ölçüm ile hareket tahmini arasındaki farkın %{100*K:.1f} kadarı düzeltmeye katılır.')
        st.progress(K,text=f'Ölçüme verilen ağırlık: %{100*K:.1f} | Tahmine: %{100*(1-K):.1f}')
        with st.expander('Kalman hesabı nasıl yapıldı?',expanded=True):
            st.write('1. Hareket tahmini yapılır. 2. Sensör ölçümü alınır. 3. Belirsizliklerden kazanç hesaplanır. 4. Ölçüm ile tahmin arasındaki farkın bir kısmı tahmine eklenir.')
            st.latex(r'K=\frac{P^-}{P^-+R}')
            st.write(f'Tahmin varyansı P⁻ = {variances[i][0]:.4f} m²; ölçüm varyansı R = {r*r:.4f} m². Kazanç = {K:.3f}.')
            st.latex(r'\hat x=\hat x^-+K(z-\hat x^-)')
            for j,label in enumerate(['Satır','Sütun']): st.write(f'{label}: {predictions[i,j]:.3f} + {gains[i][j]:.3f} × ({z[i,j]:.3f} − {predictions[i,j]:.3f}) = {estimates[i,j]:.3f} m')
        st.caption('Bu adımda '+('Kalman gerçek konuma daha yakın.' if filtered[i]<raw[i] else 'Kalman ham ölçümden daha yakın değil. Filtre her adımda iyileşme garanti etmez.'))
    def player():
        c1,c2,c3,c4=st.columns(4)
        if c1.button('▶ Başlat / Devam',key=k+'kalman_start',disabled=state['running'] or state['index']==len(path)-1): state.update(running=True,next_at=time.monotonic()+interval)
        if c2.button('⏸ Duraklat',key=k+'kalman_pause',disabled=not state['running']): state['running']=False
        if c3.button('↺ Sıfırla',key=k+'kalman_reset'): state.update(index=0,running=False,next_at=0.)
        if c4.button('Sonraki adım',key=k+'kalman_next',disabled=state['running'] or state['index']==len(path)-1): state['index']+=1
        if state['running'] and time.monotonic()>=state['next_at']: state['index']=min(state['index']+1,len(path)-1); state['next_at']=time.monotonic()+interval
        if state['index']==len(path)-1: state['running']=False
        show(state['index'])
    fragment=getattr(st,'fragment',None) or getattr(st,'experimental_fragment',None)
    if fragment is not None: fragment(run_every=.25)(player)()
    else: state['running']=False; st.caption('Otomatik oynatma için Streamlit 1.37+ gerekir.'); player()
    a=float(np.sqrt(np.mean(raw**2))); b=float(np.sqrt(np.mean(filtered**2)))
    st.markdown('**Tüm rota boyunca konum hatası (RMSE)**'); c1,c2=st.columns(2); c1.metric('Ham ölçüm',f'{a:.3f} m'); c2.metric('Kalman',f'{b:.3f} m'); st.write(f'RMSE gerçek konumdan sapmanın genel ölçüsüdür; düşük olması daha iyidir. Bu deneyde hata '+(f'%{100*(a-b)/a:.1f} azaldı.' if b<a else 'azalmadı.'))
    st.info('Konum ölçümü yapaydır; Lidar mesafesi değildir. Hareket komutu doğru biliniyor varsayılır. Kalman kestirimi rota kararını değiştirmez; hatalı kestirim duvar içine düşebilir.')

def fuzzy_live(e,k):
    st.write('A* yönü belirler; Lidar ilerleme yönündeki duvar mesafesini ölçer; bulanık mantık bu mesafeye göre hız seçer. Bu deney Bayes veya Kalman çıktısını kullanmaz.')
    method=st.radio('Hız kontrol yöntemi',['Sugeno','Mamdani'],horizontal=True,key=k+'live_method')
    st.markdown('**Ayarlanabilir mesafe üyelikleri ve referans hızlar**')
    st.caption('Mesafe değerleri tam üyelik (1) noktalarıdır. Aralarında üyelikler doğrusal değişir. Hızlar öğrenilmez; kuralları biz tasarlarız.')
    c1,c2,c3=st.columns(3)
    near=c1.slider('Yakın mesafe (m)',0.1,1.0,0.5,0.1,key=k+'near_dist')
    mid=c2.slider('Orta mesafe (m)',1.1,2.0,1.5,0.1,key=k+'mid_dist')
    far=c3.slider('Uzak mesafe (m)',2.1,5.0,2.5,0.1,key=k+'far_dist')
    c1,c2,c3=st.columns(3)
    speeds=np.array([c1.slider('Yakın hız (m/s)',0.1,0.4,0.2,0.05,key=k+'near_speed'),c2.slider('Orta hız (m/s)',0.45,0.75,0.6,0.05,key=k+'mid_speed'),c3.slider('Uzak hız (m/s)',0.8,1.0,1.0,0.05,key=k+'far_speed')])
    def local_memberships(d):
        return np.array([np.interp(d,[near,mid],[1.,0.]),np.interp(d,[near,mid,far],[0.,1.,0.]),np.interp(d,[mid,far],[0.,1.])])
    def local_sugeno(d):
        w=local_memberships(d); return float(w@speeds/w.sum())
    def local_mamdani(d):
        x=np.linspace(0,1,1001); w=local_memberships(d)
        sets=np.maximum(0,1-np.abs(x[None,:]-speeds[:,None])/.4)
        agg=np.max(np.minimum(w[:,None],sets),axis=0)
        return float(x@agg/agg.sum()),x,agg
    def local_speed(d,method):
        return 0. if d<=.5 else (local_sugeno(d) if method=='Sugeno' else local_mamdani(d)[0])
    config=(method,near,mid,far,*speeds.tolist())
    path=route_positions(e)
    if len(path)<2: st.warning('İlerlenecek rota yok.'); return
    rows=[]
    for s,t in zip(path,path[1:]):
        e.position=s; a=next(a for a,v in e.actions.items() if v==(t[0]-s[0],t[1]-s[1])); d=VirtualLidar(e).read()[a]; speed=local_speed(d,method)
        rows.append((a,d,speed))
    state=st.session_state.setdefault(k+'fuzzy_player',{'index':0,'running':False,'next_at':0.,'method':method})
    if state['method']!=method: state.update(index=0,running=False,next_at=0.,method=method)
    if state.get('config')!=config: state.update(config=config,running=False,next_at=0.)
    state['index']=min(state['index'],len(path)-1)
    def duration(i): return 1/rows[i][2] if rows[i][2]>0 else float('inf')
    def calculations(d):
        w=local_memberships(d)
        st.write(f'**Üyeliklerin kaynağı:** d = {d:.2f} m; tam üyelik noktaları {near:.2f}, {mid:.2f}, {far:.2f} m. Doğrusal geçişle yakın = {w[0]:.2f}, orta = {w[1]:.2f}, uzak = {w[2]:.2f} hesaplanır.')
        if d<=.5: st.info('Bu hesaplar hız önerisidir. Güvenlik kuralı nedeniyle uygulanan hız 0 m/s olur.')
        if method=='Sugeno':
            st.markdown('**Sugeno — ağırlıklı ortalama**')
            st.write(f'({w[0]:.2f} × {speeds[0]:.2f} + {w[1]:.2f} × {speeds[1]:.2f} + {w[2]:.2f} × {speeds[2]:.2f}) / {sum(w):.2f} = **{local_sugeno(d):.3f} m/s**')
            st.caption('Yukarıdaki ayarlanabilir hızlar bizim belirlediğimiz referans hızlardır. Robot bunları öğrenmez; Lidar mesafesinden hesapladığı üyeliklerle ağırlıklı ortalama alarak anlık hızını belirler.')
        else:
            v,x,agg=local_mamdani(d)
            st.markdown('**Mamdani — alanın ağırlık merkezi**')
            sets=np.maximum(0,1-np.abs(x[None,:]-speeds[:,None])/.4)
            fig,ax=plt.subplots(figsize=(6,2.3))
            for j,(label,color) in enumerate(zip(['Yakın','Orta','Uzak'],['firebrick','darkorange','seagreen'])):
                ax.plot(x,sets[j],color=color,alpha=.5,ls='--',label=label); ax.plot(x,np.minimum(w[j],sets[j]),color=color,lw=1.5)
            ax.fill_between(x,agg,color='royalblue',alpha=.2); ax.axvline(v,color='royalblue',lw=2,label=f'Merkez {v:.3f}'); ax.set(xlabel='Hız (m/s)',ylabel='Üyelik',ylim=(0,1.05)); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.write(f'Birleşik üyelik alanı: Σ(v × μ) / Σμ = {float(x@agg):.3f} / {float(agg.sum()):.3f} = **{v:.3f} m/s**')
            st.write('**Mamdani nasıl hesaplıyor?** Her hız kümesi ilgili üyelik değeriyle kesilir. Aynı hız noktasında en büyük üyelik alınır. Birleşik alanın ağırlık merkezi robotun hız önerisidir.')
            st.caption('Kesikli çizgiler başlangıç hız kümeleri, düz renkli çizgiler kesilmiş kümeler, mavi alan birleşik üyelik, dikey mavi çizgi hesaplanan hızdır. Yatay eksen hız (m/s), dikey eksen üyelik derecesidir (0–1).')
            st.markdown('**Sayısal hesaplama çözünürlüğü**')
            count=len(x); spacing=float(x[1]-x[0])
            c1,c2,c3=st.columns(3)
            c1.metric('Hız aralığı',f'{x[0]:g}–{x[-1]:g} m/s'); c2.metric('Örnek nokta sayısı',str(count)); c3.metric('Noktalar arası fark',f'{spacing:.3f} m/s')
            st.write(f'0 ile 1 m/s arasındaki hız ekseni {count} noktaya ayrılır (uçlar dahil). Örneğin 0,000; 0,001; 0,002; …; 1,000 m/s. Her noktada birleşik üyelik hesaplanır. Σ(v × μ) hız ile üyeliğin çarpımlarının toplamı, Σμ ise üyeliklerin toplamıdır. Bu iki toplamın oranı hız önerisini verir.')
            st.caption('1001 bir kural, eğitim turu veya sensör ölçümü sayısı değildir. Hesaplama çözünürlüğünü biz seçtik; daha sık örnekleme ağırlık merkezi yaklaşımını genellikle iyileştirir. Robot bu değeri öğrenmez.')
    def show(i):
        e.position=path[i]; fig,ax=plt.subplots(figsize=(6,4.5)); ax.imshow((np.array(e.maze)==1).astype(int),cmap='Greys',vmin=0,vmax=1)
        p=np.array(path); ax.plot(p[:,1],p[:,0],':',color='royalblue',alpha=.4,label='Planlanan rota'); ax.plot(p[:i+1,1],p[:i+1,0],color='royalblue',lw=3,label='İzlenen yol'); r,c=path[i]; ax.scatter(c,r,s=130,color='royalblue',edgecolors='white',zorder=5); ax.scatter(e.goal[1],e.goal[0],s=150,marker='s',facecolors='none',edgecolors='green',lw=2)
        if i<len(rows):
            a,d,speed=rows[i]; dr,dc=e.actions[a]; ax.plot([c,c+dc*d],[r,r+dr*d],color='darkorange',lw=3,ls='--',label=f'Lidar {d:.2f} m'); ax.set_title(f'Adım {i+1}: {speed:.3f} m/s')
        else: ax.set_title('Hedefe ulaşıldı')
        draw_lidar(ax,e,exclude=rows[i][0] if i<len(rows) else None)
        ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_xticks(np.arange(-.5,e.cols,1),minor=True); ax.set_yticks(np.arange(-.5,e.rows,1),minor=True); ax.grid(which='minor',alpha=.3); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),fontsize=8); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        if i==len(rows): st.success('Hedefe ulaşıldı.'); return
        a,d,speed=rows[i]; w=local_memberships(d); c1,c2,c3=st.columns(3); c1.metric('Lidar mesafesi',f'{d:.2f} m'); c2.metric('Uygulanan hız',f'{speed:.3f} m/s'); c3.metric('1 m hareket süresi',f'{1/speed:.2f} s' if speed else 'Durdu')
        for label,value in zip(['Yakın','Orta','Uzak'],w): st.progress(float(value),text=f'{label}: {value:.2f}')
        if not speed: st.warning('Güvenlik duruşu: mesafe 0,5 m veya altında.')
        st.markdown(f'### Bu adımın {method} hesabı ve çalışma mantığı')
        calculations(d)
    def player():
        i=state['index']; c1,c2,c3,c4=st.columns(4)
        if c1.button('▶ Başlat / Devam',key=k+'fstart',disabled=state['running'] or i==len(rows)): state.update(running=True,next_at=time.monotonic()+duration(i))
        if c2.button('⏸ Duraklat',key=k+'fpause',disabled=not state['running']): state['running']=False
        if c3.button('↺ Sıfırla',key=k+'freset'): state.update(index=0,running=False,next_at=0.)
        if c4.button('Sonraki adım',key=k+'fnext',disabled=state['running'] or i==len(rows)) and rows[i][2]>0: state['index']+=1
        i=state['index']
        if state['running'] and i<len(rows):
            if rows[i][2]<=0: state['running']=False
            elif time.monotonic()>=state['next_at']:
                state['index']+=1; i=state['index']; state['next_at']=time.monotonic()+duration(i) if i<len(rows) else 0.
        if state['index']==len(rows): state['running']=False
        show(state['index'])
    fragment=getattr(st,'fragment',None) or getattr(st,'experimental_fragment',None)
    if fragment: fragment(run_every=.25)(player)()
    else: state['running']=False; st.caption('Otomatik oynatma için Streamlit 1.37+ gerekir.'); player()
    st.caption('Hız, hücreler arasındaki bekleme süresini belirler. Fiziksel motor modeli yoktur; güvenlik kuralı 0,5 m ve altında durdurur.')

PROGRESS = [
('Manuel hareket','Henüz karar veya öğrenme yok. Ok tuşu hareketi belirler.'),
('Engel algılama','Dört komşu hücre okunur; robot hâlâ manuel hareket eder.'),
('Mesafe algılama','Lidar duvar uzaklığını gösterir; öğrenme henüz yok.'),
('Otonom planlama','Dijkstra hazır haritadan rota çıkarır; deneyim saklamaz.'),
('Hedefe yönelik planlama','A* hedef tahminiyle arar; Q tablosu yoktur.'),
('Deneyimden öğrenme','Q tablosu ödül ve ceza ile güncellenir; eğitim sonrası yönleri kendisi seçer.'),
('Belirsiz algı deneyi','Gauss ve Bayes sensör hatasını değerlendirir; öğrenilmiş politika değişmez.'),
('Konum kestirimi deneyi','Kalman konum hatasını azaltmaya çalışır; Q tablosunu değiştirmez.'),
('Hız kontrolü deneyi','Bulanık mantık A* rotasında hızı değiştirir; yeni yön öğrenmez.'),
('Adaptasyon testi','Eski Q politikası yeni duvarda sınanır; yeniden eğitimle yeni deneyim kazanır.')]

CAPABILITIES = [
('Henüz hareket bile yok.', 'Ortam sınır ve duvar kontrolü yapar. Kullanıcı yön verir; robot yalnızca geçerli komutu uygular.', 'environment.py → move(action) → is_valid(target): sınır kontrolü ve maze[row][col] != 1. Geçersizse konum değişmez.', 'Manuel', 'Yok', 'Sensör yok; ortamın hareketi reddetmesi algılama değildir.'),
('Hafta 01: engel ancak hareket denendiğinde bildirilir.', 'Hareket etmeden dört komşu hücreyi okuyabilir.', 'sensors.py → VirtualSensor.read() → her yön için is_valid(target). 0 açık, 1 duvar veya sınır.', 'Manuel', 'Yok', 'Aynı ortam bilgisi bu kez hareketten önce sensör çıktısına dönüşür. Uzaklık ölçülmez.'),
('Hafta 02: sadece bitişik hücre açık mı kapalı mı bilinir.', 'Her yönde ilk engelin yüzeyine kadar mesafe ölçer.', 'lidar.py → VirtualLidar.measure(): ışın boyunca hücreleri sayar; (steps − 0.5) × hücre boyu. Dört yönlü ideal sanal ölçüm.', 'Manuel', 'Yok', 'İki açık yönün mesafesi farklı olabilir. Lidar bunu ayırır; henüz yön seçmez.'),
('Hafta 03: çevre bilgisi var ama kullanıcı yön seçiyor.', 'Bilinen haritadan en düşük maliyetli rotayı çıkarıp uygular.', 'algorithms/dijkstra.py → find_path; komşuların g maliyetleri güncellenir; MazeAgent.move_to ile rota uygulanır.', 'Otonom rota — Dijkstra', 'Yok', 'Sensör ışınlarından harita oluşturmaz; hazır haritayı kullanır. Her adım için kullanıcı gerekmez.'),
('Hafta 04: arama hedefe uzaklığı dikkate almaz.', 'g + h ile hedefe yönelik arama yapar.', 'algorithms/astar.py → find_path; Manhattan h, f=g+h; en düşük f öncelikli. Robot planlanan rotayı uygular.', 'Otonom rota — A*', 'Yok', 'Aynı en kısa maliyeti daha az düğüm inceleyerek bulabilir. Öğrenilmiş politika yok.'),
('Hafta 05: her rota haritadan hesaplanır; deneyim saklanmaz.', 'Ödül ve ceza ile yön değerlerini öğrenir, testte Q tablosundan yön seçer.', 'Q-Learning → konum, eylem, ödül, yeni konum → Q güncellemesi; testte argmax Q. Engel kontrolü ortamda yapılır.', 'Otonom politika — eğitim sonrası', 'Var: eğitim sırasında', '1000 episode ayrı eğitim turlarıdır. Testte Q sabit kalır; sensör mesafesi Q durumuna dahil değildir.'),
('Hafta 06: ideal ortam ve kesin konum varsayımı.', 'Gürültülü Lidar mesafesi ve bu mesafeden üretilen engel uyarısının güvenilirliğini değerlendirir.', 'noise.py → Gauss mesafe hatası; Bayes → önsel ve uyarı olasılıklarından posterior. A* rotası üzerinde deney.', 'Otonom rota — A* deneyinde', 'Yeni öğrenme yok', 'Gauss hata üretir, Bayes uyarıyı değerlendirir; ikisi de Q politikasını veya rotayı değiştirmez.'),
('Hafta 07: sensör hatası incelenir fakat konum kestirimi yok.', 'Hareket tahmini ile gürültülü konum ölçümünü birleştirir.', 'Kalman tahmin ve düzeltme adımları; gerçek, ham ve kestirilen konum ile RMSE karşılaştırılır.', 'Otonom rota — A* deneyinde', 'Yeni öğrenme yok', 'Kestirim hatasını azaltmaya çalışır; kestirilen konum ana rota kararına geri beslenmez.'),
('Hafta 08: rota var ancak hız mesafeye göre ayarlanmıyor.', 'İlerleme yönündeki Lidar mesafesinden otomatik hız seçer.', 'fuzzy.py → memberships → Sugeno / Mamdani → safe_speed; hareket süresi = mesafe / hız.', 'Otonom rota ve hız — deneyde', 'Yeni öğrenme yok', 'A* yönü, bulanık mantık hızı belirler. Ana Q politikası değişmez; fiziksel motor modeli yok.'),
('Hafta 09: ortam değişince eski öğrenilmiş politikanın başarısı bilinmiyor.', 'Yeni engelde eski Q politikasını sınar ve yeniden eğitimle uyumu ölçer.', 'QLearning.train → eski Q; yeni duvar → sabit politika testi → yeniden train → yeni test; benchmark.py karşılaştırması.', 'Otonom politika — testte', 'Var: yeniden eğitimde', 'Yeni duvar otomatik eğitim başlatmaz; deney kullanıcı tarafından başlatılır. Başarı ölçülür, garanti edilmez.')]

TEACHER_EXPLANATIONS = [
    'İlk hafta robotun ortamını ve hareket kurallarını oluşturduk. Ben yön komutu veriyorum; environment.py hedef hücreyi kontrol ediyor. Duvar veya sınır varsa hareket reddediliyor. Bu sensör algılaması değil, ortam kuralıdır. Robot henüz kendi yönünü seçemiyor.',
    'Önceki hafta engel ancak hareket denendiğinde ortaya çıkıyordu. Şimdi VirtualSensor.read() ile hareketten önce dört komşuyu okuyabiliyoruz: 0 açık, 1 engel. Robot çevresini algılıyor ama yönü hâlâ ben seçiyorum. Mesafe bilgisi henüz yok.',
    'İkili sensör sadece komşunun açık olup olmadığını söylüyordu. Sanal Lidar dört yönde ilk duvara kadar hücreleri sayarak metre cinsinden uzaklık hesaplıyor. Böylece iki açık yönün uzaklığını ayırt edebiliyoruz. Robot henüz kendi rotasını seçmiyor.',
    'Önceki haftalarda yönleri ben veriyordum. Dijkstra ile robot bilinen haritadan en düşük maliyetli rotayı hesaplayıp kendisi uyguluyor. Ben yalnızca görevi başlatıyorum. Bu ilk otonom hareket aşamamız; sensörlerden harita çıkarmıyor ve deneyimden öğrenmiyor.',
    'Dijkstra birikmiş maliyeti kullanıyordu. A* buna Manhattan hedef tahminini ekliyor ve en küçük f=g+h değerini seçiyor. Robot manuel yön komutu olmadan hedefe gidiyor; aynı rota maliyetini daha az düğüm inceleyerek bulabilir. Henüz deneyimlerinden öğrenmiyor.',
    'A* her seferinde haritadan rota hesaplıyordu. Q-Learning ise hedefe +100, engele −10, normal harekete −1 ödül vererek yön değerlerini öğreniyor. Her episode başında konum sıfırlanıyor ama Q tablosu korunuyor. Eğitim sonrası robot en yüksek Q değerli yönü kendisi seçiyor; testte tablo değişmiyor.',
    'Önceki deneylerde ortam bilgisi hatasızdı. Gauss ile Lidar mesafesine yapay hata ekliyoruz; Bayes ile aynı Lidar ölçümünün uyarısının ardından engel olasılığını güncelliyoruz. Robot A* rotasında otomatik ilerliyor fakat bu ölçümler rotayı veya Q tablosunu değiştirmiyor.',
    'Önceki hafta ölçüm belirsizliğini inceledik. Şimdi hareket tahmini ile gürültülü konum ölçümünü Kalman filtresinde birleştiriyoruz. Gerçek, ham ve kestirilen konumu karşılaştırıp RMSE ile hatayı ölçüyoruz. Bu ayrı deneyde kestirim henüz rota kararına geri beslenmiyor.',
    'Önceki haftalarda rota üzerinde hız kararı yoktu. Şimdi Lidar mesafesinin yakın, orta ve uzak üyeliklerinden seçilen yöntemle hız üretiyoruz. A* yönü, bulanık mantık animasyon hızını belirliyor. Bu yeni bir öğrenme değil, kurala dayalı otomatik kontroldür.',
    'Robotun öğrendiği politikanın ortam değişince işe yarayıp yaramadığını test ediyoruz. Yeni duvar ekleyip eski Q tablosunu değiştirmeden deniyoruz; sonra yeniden eğitim başlatıp sonucu karşılaştırıyoruz. Robot yönleri kendi seçiyor fakat yeniden eğitimi kullanıcı başlatıyor. Adaptasyonu başarı ve deneme sayısıyla ölçüyoruz.'
]

WEEK_SUMMARY = [
    ('Labirentte hareket etme ve geçerli konumda kalma.', 'Matris: 0 açık, 1 duvar, 2 başlangıç, 3 hedef. Konum (satır, sütun); move() ve is_valid() hedef hücreyi kontrol eder.', 'Dört yönlü ayrık hareket yeterli; fiziksel motor ve eklem olmadığı için sürekli kinematik ve Jacobian gerekmez.', 'Robot henüz çevresini algılamaz. Duvara geçişi ortam engeller; sonraki hafta hareket öncesi algılama eklenir.'),
    ('Hareket etmeden önce dört komşudaki engeli algılama.', 'VirtualSensor.read() her komşuyu is_valid() ile okur: 0 açık, 1 engel veya sınır.', 'İkili sensör komşu engel bilgisi için yeterli; kamera, radar, GPS ve IMU gerekmez.', 'Hafta 01 ortam hareketi reddediyordu; şimdi robot önceden bilgi alıyor. Yön hâlâ manuel, mesafe bilinmiyor.'),
    ('Engelin yalnızca varlığını değil, uzaklığını da ölçme.', 'VirtualLidar.measure() dört yönde ilk engele kadar hücre sayar. Mesafe = (hücre sayısı − 0,5) × hücre boyu.', 'Dört yönlü sanal Lidar yeterli; gerçek lazer uçuş süresi ve 360° tarama modellenmez.', 'İkili sensör iki açık yönü ayıramazken Lidar uzaklıklarını ayırır. Robot henüz yönünü kendi seçmez.'),
    ('Manuel yön komutu olmadan kendi rotasını hesaplayıp uygulama.', 'Dijkstra en küçük birikmiş g maliyetini seçer; her hareket 1 maliyetlidir. MazeAgent planlanan hücrelere ilerler.', 'Bilinen haritada optimal rota sağlar; BFS eşit maliyette yeterli olsa da Dijkstra farklı pozitif maliyetlere genişletilebilir.', 'Otonom hareket ilk kez başlar. Hazır harita kullanılır; sensörlerden harita çıkarılmaz ve deneyimden öğrenme yoktur.'),
    ('Hedefe yönelik daha verimli rota arama.', 'A* en küçük f=g+h değerini seçer. g birikmiş maliyet, h Manhattan hedef uzaklığı tahminidir.', 'Çapraz hareket olmadığı için Manhattan uygundur; Dijkstra hedef tahmini kullanmaz, Öklid daha gevşek bir alt sınırdır.', 'Robot zaten otonomdu; şimdi arama verimliliği gelişiyor. Aynı optimal maliyet daha az düğümle bulunabilir; henüz öğrenme yok.'),
    ('Ödül ve ceza deneyimlerinden kendi hareket politikasını öğrenme.', 'Q-Learning konum ve yön değerlerini günceller: hedef +100, engel −10, normal hareket −1. Her episode konumu sıfırlar, Q tablosunu korur.', 'A* ve Dijkstra hazır haritadan planlar; Q-Learning deneyimlerden öğrenir. Testte en yüksek Q değerli yön seçilir.', 'Gerçek öğrenme bu hafta başlar. Eğitim sonrası testte Q sabittir; Lidar ölçümleri Q durumuna dahil değildir.'),
    ('Hatalı sensör ölçümlerini ve engel uyarısının güvenilirliğini değerlendirme.', 'Gauss Lidar mesafesine yapay hata ekler; Bayes aynı Lidar ölçümünden üretilen uyarıyla engel olasılığını günceller.', 'İdeal sensör hatasızdır; gerçekçi belirsizliği incelemek için bu iki farklı yöntem kullanılır.', 'A* rotasında ayrı deney yapılır. Gauss hatayı düzeltmez; Bayes rotayı veya Q tablosunu değiştirmez.'),
    ('Gürültülü konum ölçümünden daha güvenilir konum kestirimi üretmeye çalışma.', 'Kalman hareket tahmini ile ölçümü birleştirir. Gerçek, ham ve kestirilen konum RMSE ile karşılaştırılır.', 'Doğrusal deney modeli için Kalman yeterli; EKF doğrusal olmayan modeller, SLAM bilinmeyen harita ve konum içindir.', 'Önceki hafta hata incelendi; şimdi konum hatası azaltılmaya çalışılır. Kestirim henüz rota kararına geri beslenmez.'),
    ('Engel mesafesine göre otomatik hız ayarlama.', 'Lidar mesafesi yakın, orta, uzak üyeliklerine çevrilir. Seçilen yöntem bu üyeliklerden anlık hız üretir; hesaplama aşağıda gösterilir.', 'Keskin eşik yerine kademeli hız seçilir; güvenlik duruşu ayrı uygulanır.', 'A* yönü, bulanık mantık animasyon hızını belirler. Bu kurala dayalı kontroldür; yeni öğrenme veya fiziksel motor kontrolü değildir.'),
    ('Öğrenilen politikanın değişen ortamda başarısını ve yeniden eğitimle uyumunu sınama.', 'Yeni duvar eklenir; eski Q politikası sabitken test edilir, ardından yeniden eğitim ve yeni test yapılır. Başarı, deneme ve süre karşılaştırılır.', 'Tek deneme yerine farklı seed ve medyan süre kullanılır; eğitim süresi ile rota süresi ayrılır.', 'Robot yönleri kendi seçer; yeniden eğitimi kullanıcı başlatır. Adaptasyon ölçülür, garanti edilmez.')
]

def development(n):
    _, _, _, autonomy, learning, _ = CAPABILITIES[n-1]
    gain, how, why, note = WEEK_SUMMARY[n-1]
    c1,c2=st.columns(2)
    c1.metric('Hareket kontrolü',autonomy)
    c2.metric('Deneyimden öğrenme',learning)
    st.markdown('#### Robota ne kazandırdık?')
    st.write(gain)
    st.markdown('**Nasıl çalışıyor?** '+how)
    st.markdown('**Neden bu yöntem?** '+why)
    st.info(note)
    st.markdown('#### Robotun yetenek gelişimi')
    abilities = ['Ortam hareket kontrolü','Komşu engel algılama','Mesafe ölçme','Otonom rota uygulama','Hedefe yönelik arama','Deneyimden politika öğrenme','Belirsiz sensör değerlendirme*','Konum kestirimi*','Otomatik hız kontrolü*','Yeniden eğitimle adaptasyon testi']
    segments = ''.join(f'<div style="flex:1;text-align:center"><div style="height:9px;border-radius:5px;background:{"#16a34a" if i<n else "#2563eb" if i==n else "#94a3b855"}"></div><small>{i:02d}</small></div>' for i in range(1,11))
    items = []
    for i,label in enumerate(abilities,1):
        color = '#16a34a' if i<n else '#2563eb' if i==n else '#94a3b8'
        symbol = '✓' if i<n else '●' if i==n else '○'
        status = 'Gösterildi' if i<n else 'Bu hafta' if i==n else 'Henüz yok'
        items.append(f'<div style="display:flex;align-items:center;gap:10px;padding:6px 8px;border-left:3px solid {color};border-radius:5px;background:{color}0d"><span style="color:{color};font-weight:700">{symbol}</span><span style="flex:1">{label}</span><small style="color:{color};font-weight:600">{status}</small></div>')
    st.markdown('<div style="display:flex;gap:5px;margin-bottom:12px">'+segments+'</div><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:6px">'+''.join(items)+'</div>',unsafe_allow_html=True)
    st.caption('Yeşil: önceki haftada gösterildi · Mavi: bu hafta · Gri: henüz yok. * Ayrı deneyler; tüm yetenekler tek navigasyon algoritmasına entegre değildir. Gösterge öğrenme başarı yüzdesi değildir.')
    st.divider()

def adaptation_demo(e,k):
    st.markdown('### Aynı labirentte öğrenme ve değişen ortam')
    st.write('Hafta 06’daki öğrenme mantığıyla ilk haritada eğitim yapılır. Sonra (2,3) hücresine duvar eklenir. Eski Q tablosu yeni duvarı bilmez; yeniden eğitim yeni ödül ve cezalarla tabloyu günceller.')
    if st.button('Öğrenme ve adaptasyon deneyini hazırla',key=k+'adapt_prepare'):
        old=copy.deepcopy(e); old.reset(); q=QLearning(old); q.train(1000); new=copy.deepcopy(old); new.maze[2][3]=1; new.reset()
        def trial(world,learner):
            world.reset(); path=[world.position]; collisions=0
            for _ in range(200):
                a=int(np.argmax(learner.q[world.position])); moved=world.move(learner.actions[a]); collisions+=int(not moved); path.append(world.position)
                if world.is_goal(): break
            return path,collisions,world.is_goal()
        first=trial(old,q); stale=trial(new,q); q.env=new; q.train(1000); fresh=trial(new,q)
        st.session_state[k+'adapt_data']=(old,new,[first,stale,fresh])
    data=st.session_state.get(k+'adapt_data')
    if data:
        old,new,results=data; labels=['İlk eğitim sonrası','Yeni duvar — eski Q','Yeni duvar — yeniden eğitim']; choice=st.radio('Aşama',labels,key=k+'adapt_choice'); j=labels.index(choice); path,collisions,success=results[j]; w=copy.deepcopy(old if j==0 else new)
        i=st.slider('Hareket denemesi',0,len(path)-1,0,key=k+'adapt_step'+str(j)); play=st.button('Aşamayı oynat',key=k+'adapt_play'); slot=st.empty(); info=st.empty()
        for t in (range(len(path)) if play else [i]):
            w.position=path[t]; plot_world(w,path[:t+1],rays=True,slot=slot); info.write(f'Deneme {t}/{len(path)-1} | Konum {w.position}');
            if play: time.sleep(.04)
        st.write(f'Sonuç: {"Başarılı" if success else "Başarısız"}; {len(path)-1} deneme, {collisions} engel.')
        st.dataframe([{'Aşama':label,'Başarı':r[2],'Deneme':len(r[0])-1,'Engel':r[1]} for label,r in zip(labels,results)])
        st.caption('Bu tek seed ile canlı örnektir. Eski politika testi Q değerlerini güncellemez. Yeniden eğitim ayrı işlemdir.')

def lesson(n):
    k=f'L{n}_'; e=world(k+'env')
    titles=['Ajan, matris ve vektör','Sanal sensörler','Sanal Lidar','Dijkstra','A*','Q-Learning','Gauss ve Bayes','Kalman','Bulanık mantık','Performans analizi']
    st.header(f'Hafta {n:02d} — {titles[n-1]}'); development(n)
    if n<=3:
        manual(e,k); plot_world(e,rays=n==3)
        if n==2: st.caption('Aşağıdaki sensör tablosu mevcut konumdan, bir sonraki komut verilmeden okunur.')
    if n==1:
        st.caption('Mavi robot, yeşil hedef, siyah duvar. Oklar robotu bir hücre ilerletir; duvar varsa konum değişmez.')
    elif n==2:
        st.table([{'Yön': {'up':'Yukarı','down':'Aşağı','left':'Sol','right':'Sağ'}[a], 'Algı': 'Engel / sınır' if v else 'Açık'} for a,v in VirtualSensor(e).read().items()])
    elif n==3:
        st.table([{'Yön': {'up':'Yukarı','down':'Aşağı','left':'Sol','right':'Sağ'}[a], 'Duvar yüzeyine mesafe (m)':d} for a,d in VirtualLidar(e).read().items()])
        st.caption('Hafta 02 ile karşılaştır: açık komşu 0 olarak görünürken Lidar o yöndeki uzaklığı metre olarak verir. Kırmızı ışınlar gerçek simülasyon ölçümleridir. Hücre kenarı 1 m; komşu duvar yüzeyi merkezden 0,5 m uzaktadır.')
    elif n in (4,5):
        search_lesson(e,k,n==5)
    elif n==6:
        q_live(e,k)
    elif n==7:
        bayes_live(e,k)
    elif n==8:
        kalman_live(e,k)
    elif n==9:
        fuzzy_live(e,k)
    else:
        adaptation_demo(e,k)

def random_world(rows,cols,density,seed):
    rng=random.Random(seed); e=MazeEnvironment(); e.rows=rows; e.cols=cols; e.start=(0,0); e.goal=(rows-1,cols-1); e.position=e.start
    # Reserve a randomly shuffled monotone route, guaranteeing reachability.
    moves=[(1,0)]*(rows-1)+[(0,1)]*(cols-1); rng.shuffle(moves); r=c=0; protected={(r,c)}
    for dr,dc in moves: r+=dr; c+=dc; protected.add((r,c))
    e.maze=[[int((r,c) not in protected and rng.random()<density) for c in range(cols)] for r in range(rows)]; e.maze[0][0]=2; e.maze[-1][-1]=3
    return e

def tests():
    st.header('Farklı Testler — Dinamik Labirent')
    st.caption('Farklı haritalarda rota planlama ve öğrenme yöntemlerini aynı koşullarda sınayın.')
    k='test_'; e=world(k+'env')
    with st.container(border=True):
        st.subheader('1. Labirent ayarları')
        c1,c2,c3,c4=st.columns(4)
        rows=c1.slider('Satır',5,15,5,key=k+'rows')
        cols=c2.slider('Sütun',5,15,5,key=k+'cols')
        density=c3.slider('Duvar olasılığı',0.,.8,.35,key=k+'density',help='Korunan başlangıç-hedef yolu dışındaki hücrelerin duvar olma olasılığı.')
        size=c4.selectbox('Hücre kenarı (m)',[1.,2.,3.],key=k+'size',help='Bir hareketin fiziksel mesafesi; rota maliyeti yine bir adımdır.')
        if st.button('Rastgele labirent oluştur',key=k+'random',use_container_width=True):
            seed=random.randrange(2**32); e=random_world(rows,cols,density,seed); st.session_state[k+'env']=e; st.session_state[k+'seed']=seed; st.session_state.pop(k+'q',None)
            for a in ['Dijkstra','A*','Q-Learning']: st.session_state[k+a+'path']=[]
            st.session_state.pop(k+'r',None); st.session_state.pop(k+'c',None); st.session_state.pop(k+'comparison',None)
        st.caption(f"Seed: {st.session_state.get(k+'seed','Orijinal')} — Rastgele haritanın üretim anahtarı.")
        with st.expander('Duvar ekle / kaldır'):
            c1,c2=st.columns(2)
            r=c1.number_input('Duvar satırı',0,e.rows-1,0,key=k+'r'); c=c2.number_input('Duvar sütunu',0,e.cols-1,0,key=k+'c')
            if st.button('Duvar ekle / kaldır',key=k+'wall'):
                if (r,c) in (e.start,e.goal): st.warning('Başlangıç ve hedef değiştirilemez.')
                else:
                    e.maze[r][c]=0 if e.maze[r][c]==1 else 1; e.reset()
                    for a in ['Dijkstra','A*','Q-Learning']: st.session_state[k+a+'path']=[]
                    st.session_state.pop(k+'comparison',None)
            st.caption('Eski Q tablosu korunur. Elle duvar eklemek hedefi erişilemez yapabilir.')
    c1,c2,c3=st.columns(3)
    c1.metric('Harita',f'{e.rows} × {e.cols}')
    c2.metric('Fiziksel alan',f'{e.rows*size:g} × {e.cols*size:g} m')
    c3.metric('Duvar sayısı',sum(v==1 for row in e.maze for v in row))
    with st.container(border=True):
        st.subheader('2. Karar verme yöntemi')
        mode=st.radio('Yöntem türü',['Yol planlama — Harita tabanlı','Pekiştirmeli öğrenme — Deneyim tabanlı'],key=k+'decision_mode')
        if mode=='Yol planlama — Harita tabanlı':
            name=st.radio('Yol planlama algoritması',['Dijkstra','A*'],horizontal=True,key=k+'planning_alg')
        else:
            name='Q-Learning'
            st.markdown('**Pekiştirmeli öğrenme algoritması: Q-Learning**')
        q=st.session_state.get(k+'q')
        if name=='Q-Learning':
            st.caption('Deneyim tabanlı öğrenme: ödül ve cezalarla Q tablosu güncellenir.')
            ep=st.number_input('Eğitim turu (episode)',100,20000,2000,100,key=k+'ep',help='Her episode başlangıçtan hedefe ulaşma denemesidir. Hareket sınırı harita boyutuna göre belirlenir.')
            if st.button('Q-Learning eğit / yeniden eğit',key=k+'train',type='primary',use_container_width=True):
                if q is None: q=QLearning(e)
                with st.spinner('Robot deneyimlerinden öğreniyor...'):
                    q.env=e; q.train(int(ep),max_steps=max(200,e.rows*e.cols*4))
                st.session_state[k+'q']=q; st.session_state[k+'Q-Learningpath']=[]; st.session_state.pop(k+'comparison',None)
            if q is not None: st.success(f'Q tablosu hazır — toplam {len(q.history)} eğitim turu.')
        else:
            st.info('Harita tabanlı rota planlama — eğitim ve episode gerekmez. '+('Dijkstra biriken maliyeti kullanır.' if name=='Dijkstra' else 'A* biriken maliyeti ve hedefe kalan Manhattan tahminini kullanır.'))
    left,right=st.columns([2,1])
    with left:
        st.subheader('3. Labirent ve robot')
        alg={'Dijkstra':Dijkstra(e),'A*':AStar(e),'Q-Learning':q}[name]
        if alg is None: plot_world(e,size=size,rays=True); st.info('Önce Q-Learning eğit.')
        else: route_demo(e,k+name,alg,size)
    with right:
        st.subheader('Anlık durum')
        st.metric('Robot konumu',str(e.position))
        st.metric('Hedef',str(e.goal))
        st.markdown('**Lidar mesafeleri**')
        st.caption('Robot merkezinden dört yöndeki ilk duvar veya sınıra kadar ölçülen uzaklık.')
        labels={'up':'Yukarı','down':'Aşağı','left':'Sol','right':'Sağ'}
        for direction,distance in VirtualLidar(e,cell_size=size).read().items():
            st.write(f'{labels.get(direction,direction)}: **{distance:g} m**')
        st.caption('Mavi kesikli çizgi: rota · Kırmızı kesikli çizgi: Lidar · Yeşil kare: hedef.')
    with st.container(border=True):
        st.subheader('4. Algoritmaları karşılaştır')
        st.caption('Aynı haritada rota başarısı, adım, mesafe ve tek rota hesaplama süresi karşılaştırılır. Eğitim süresi dahil değildir.')
        if st.button('Üç algoritmayı karşılaştır',key=k+'compare',use_container_width=True):
            results=[]
            for label,a in [('Dijkstra',Dijkstra(e)),('A*',AStar(e)),('Q-Learning',q)]:
                if a is None:
                    results.append({'Algoritma':label,'Başarı':'Eğitim gerekli','Adım':None,'Metre':None,'ms':None}); continue
                t=time.perf_counter(); p=a.find_path(e.start,e.goal); elapsed=(time.perf_counter()-t)*1000
                results.append({'Algoritma':label,'Başarı':'Başarılı' if p else 'Rota yok','Adım':len(p)-1 if p else None,'Metre':(len(p)-1)*size if p else None,'ms':round(elapsed,3)})
            st.session_state[k+'comparison']=(size,results)
        comparison=st.session_state.get(k+'comparison')
        if comparison and comparison[0]==size: st.dataframe(comparison[1],use_container_width=True,hide_index=True)
        elif comparison: st.caption('Hücre boyutu değişti. Karşılaştırmayı yeniden çalıştırın.')

def academic_report_pdf(parts, figures=None):
    # Matplotlib is already required by the maze application.
    from io import BytesIO
    from matplotlib.backends.backend_pdf import PdfPages
    import ast, textwrap
    buffer = BytesIO()
    with PdfPages(buffer) as pdf:
        page = 0
        fig = None
        col = 0
        y = 0
        def new_page(first=False):
            nonlocal fig, page, col, y
            if fig is not None:
                pdf.savefig(fig); plt.close(fig)
            page += 1
            fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
            col = 0; y = .94
            if first:
                fig.text(.5,.955,'\n'.join(textwrap.wrap(parts[0][2:],width=66)),ha='center',va='top',fontsize=16,fontfamily='DejaVu Serif',linespacing=1.15)
                for i, author_line in enumerate(parts[1].splitlines()):
                    fig.text(.5,.875-i*.019,author_line,ha='center',va='top',fontsize=11 if i==0 else 9,fontfamily='DejaVu Serif')
                y=.765
            fig.text(.5,.035,str(page),ha='center',fontsize=8)
        def ensure(height):
            nonlocal col,y
            if y-height < .065:
                if col==0: col=1; y=.765 if page==1 else .94
                else: new_page()
        def line(text, size=9, bold=False, gap=.015):
            nonlocal y
            ensure(gap)
            fig.text(.075 if col==0 else .52,y,text,va='top',fontsize=size,fontfamily='DejaVu Serif',fontweight='bold' if bold else 'normal')
            y-=gap
        def paragraph(text, bold=False):
            nonlocal y
            for row in textwrap.wrap(text,width=46 if bold else 52,break_long_words=True):
                line(row,9,bold)
            y-=.009
        new_page(True)
        for part in parts[2:]:
            if part.startswith('@FIG:'):
                import matplotlib.image as mpimg
                from io import BytesIO
                image_bytes, caption = figures[part[5:]]
                ensure(.30)
                ax = fig.add_axes([.075 if col==0 else .52,y-.245,.405,.24])
                ax.imshow(mpimg.imread(BytesIO(image_bytes),format='png')); ax.axis('off')
                y-=.25; paragraph(caption)
            elif part.startswith('## '):
                ensure(.065); paragraph(part[3:],True)
            elif part.startswith('[{'):
                for row in ast.literal_eval(part):
                    paragraph(' | '.join(f'{k}: {v}' for k,v in row.items()))
            else:
                for item in part.splitlines():
                    if item.strip(): paragraph(item)
        pdf.savefig(fig); plt.close(fig)
    return buffer.getvalue()

@st.cache_data(show_spinner=False)
def report_adaptation():
    e=MazeEnvironment()
    old=copy.deepcopy(e); old.reset(); q=QLearning(old); q.train(1000); new=copy.deepcopy(old); new.maze[2][3]=1; new.reset()
    def trial(world,learner):
        world.reset(); path=[world.position]; collisions=0
        for _ in range(200):
            a=int(np.argmax(learner.q[world.position])); moved=world.move(learner.actions[a]); collisions+=int(not moved); path.append(world.position)
            if world.is_goal(): break
        return path,collisions,world.is_goal()
    first=trial(old,q); stale=trial(new,q); q.env=new; q.train(1000); fresh=trial(new,q)
    return old,new,[first,stale,fresh],q.history

@st.cache_data(show_spinner=False)
def report_figures():
    from io import BytesIO
    out={}
    def save(key,fig,caption):
        fig.tight_layout(); b=BytesIO(); fig.savefig(b,format='png',dpi=180,bbox_inches='tight'); plt.close(fig); out[key]=(b.getvalue(),caption)
    def maze(ax,e,path,title):
        ax.imshow(np.array(e.maze)==1,cmap='Greys',vmin=0,vmax=1)
        if path: ax.plot([p[1] for p in path],[p[0] for p in path],'-o',color='royalblue',ms=3)
        ax.scatter(e.start[1],e.start[0],c='blue',s=35); ax.scatter(e.goal[1],e.goal[0],c='green',marker='s',s=35)
        ax.set_xticks(range(e.cols)); ax.set_yticks(range(e.rows)); ax.set_title(title,fontsize=9)
        ax.set_xlim(-.5,e.cols-.5); ax.set_ylim(e.rows-.5,-.5)
    e=MazeEnvironment(); e.reset()
    fig,ax=plt.subplots(figsize=(4,3)); maze(ax,e,[], 'Başlangıç ortamı'); draw_lidar(ax,e)
    save('lidar',fig,'Şekil 1. Başlangıç konumu, hedef, engeller ve dört yönlü sanal Lidar.')
    fig,axs=plt.subplots(1,2,figsize=(6,3)); paths=[]
    for ax,cls,name in zip(axs,[Dijkstra,AStar],['Dijkstra','A*']):
        a=cls(e); path=a.find_path(e.start,e.goal); paths.append(path); maze(ax,e,path,f'{name}: {len(path)-1} adım, {a.visited_count} düğüm')
    save('routes',fig,'Şekil 2. Aynı haritada Dijkstra ve A* tarafından hesaplanan rotalar.')
    old,new,trials,history=report_adaptation()
    fig,axs=plt.subplots(1,3,figsize=(7,3))
    for ax,w,r,title in zip(axs,[old,new,new],trials,['İlk eğitim','Eski Q','Yeniden eğitim']):
        maze(ax,w,r[0],title); ax.set_xlabel(f'{len(r[0])-1} deneme / {r[1]} engel',fontsize=8)
    save('adapt',fig,'Şekil 3. Yeni duvar öncesi, eski politika testi ve yeniden eğitim sonrası rota. Başarısız testte tekrarlar üst üste çizilir.')
    fig,ax=plt.subplots(figsize=(5,3)); steps=np.array([r['steps'] for r in history]); window=50
    ax.plot(np.arange(window,len(steps)+1),np.convolve(steps,np.ones(window)/window,mode='valid')); ax.axvline(1000,ls='--',color='gray'); ax.set(xlabel='Eğitim turu',ylabel='Ortalama hareket denemesi'); ax.grid(alpha=.2)
    save('learning',fig,'Şekil 4. Q-Learning eğitiminde 50 turluk hareketli ortalama; kesikli çizgi ortam değişimini gösterir.')
    import math
    fig,ax=plt.subplots(figsize=(5,3)); x=np.linspace(-.3,2.3,300); sigma=.2
    for mu,label in [(.5,'Engel'),(1.5,'Açık komşu')]: ax.plot(x,np.exp(-.5*((x-mu)/sigma)**2)/(sigma*np.sqrt(2*np.pi)),label=label)
    ax.axvline(1,ls='--',color='gray',label='Uyarı eşiği'); ax.set(xlabel='Ölçüm (m)',ylabel='Olasılık yoğunluğu'); ax.legend(fontsize=8)
    save('bayes',fig,'Şekil 5. Bayes uyarı modelinin Gauss kalibrasyonu: σ=0,2 m; eşik 1 m. Eğriler ölçüm yoğunluğudur, sonsal olasılık değildir.')
    truth=np.array(paths[1],dtype=float); z=truth+np.random.default_rng(42).normal(0,.5,truth.shape); x=truth[0].copy(); P=np.ones(2); estimates=[]
    for i in range(len(truth)):
        if i: x=x+truth[i]-truth[i-1]; P=P+.2**2
        K=P/(P+.5**2); x=x+K*(z[i]-x); P=(1-K)*P; estimates.append(x.copy())
    estimates=np.array(estimates); fig,ax=plt.subplots(figsize=(4,3.5)); maze(ax,e,paths[1],'Kalman konum kestirimi')
    ax.plot(z[:,1],z[:,0],'x--',label='Ham ölçüm'); ax.plot(estimates[:,1],estimates[:,0],'^-',label='Kalman'); ax.legend(fontsize=8); ax.set_xlim(min(-.5,z[:,1].min()-.1),max(e.cols-.5,z[:,1].max()+.1)); ax.set_ylim(max(e.rows-.5,z[:,0].max()+.1),min(-.5,z[:,0].min()-.1))
    raw=np.sqrt(np.mean(np.sum((z-truth)**2,axis=1))); filt=np.sqrt(np.mean(np.sum((estimates-truth)**2,axis=1)))
    save('kalman',fig,f'Şekil 6. Gerçek rota, ham konum ve Kalman kestirimi. RMSE: ham {raw:.3f} m, Kalman {filt:.3f} m; seed 42.')
    fig,axs=plt.subplots(2,1,figsize=(5,4)); ds=np.linspace(.5,4,120); w=np.array([memberships(d) for d in ds]);
    for i,label in enumerate(['Yakın','Orta','Uzak']): axs[0].plot(ds,w[:,i],label=label)
    axs[0].legend(fontsize=8); axs[0].set(ylabel='Üyelik');
    for method in ['Sugeno','Mamdani']: axs[1].plot(ds,[safe_speed(d,method) for d in ds],label=method)
    axs[1].set(xlabel='Lidar mesafesi (m)',ylabel='Hız (m/s)'); axs[1].legend(fontsize=8)
    save('fuzzy',fig,'Şekil 7. Varsayılan mesafe üyelikleri ve Sugeno/Mamdani hız eğrileri; 0,5 m güvenlik duruşu uygulanır.')
    return out

def project_report():
    st.header('Proje Sunumu ve Akademik Rapor')
    st.title('Kendi Kendine Öğrenen Otonom Labirent Ajanı: Yol Planlama, Pekiştirmeli Öğrenme, Olasılıksal Algılama ve Bulanık Mantık')
    st.markdown('**Mansur Emin Kaya**  \nYapay Zeka ve Veri Mühendisliği Anabilim Dalı, Fen Bilimleri Enstitüsü  \nKaradeniz Teknik Üniversitesi, Trabzon, Türkiye  \nÖğrenci No: 460936 · Otonom Zeki Sistemler  \nDers Sorumlusu: Dr. Öğr. Üyesi Ercüment Öztürk')
    sections = [
        ('Özet', '''Bu çalışmada iki boyutlu ayrık bir labirent ortamında algılama, karar verme, hareket, pekiştirmeli öğrenme ve hız kontrolü yeteneklerine sahip bir yazılım ajanı geliştirilmiştir. Dijkstra ve A* ile harita tabanlı planlama, Q-Learning ile deneyim tabanlı öğrenme incelenmiştir. Gauss ve Bayes ile sensör belirsizliği, Kalman filtresi ile konum kestirimi, Sugeno ve Mamdani ile mesafeye bağlı hız kontrolü modellenmiştir. Değişen ortamda eski politikanın başarısı ve yeniden eğitimin etkisi ayrı bir deneyle değerlendirilir.'''),
        ('I. Giriş', '''Temel problem, başlangıç konumundaki ajanın engellere çarpmadan hedefe ulaşmasıdır. Amaç yalnızca bir rota bulmak değil, hazır haritadan planlama ile ödül ve cezalardan öğrenme arasındaki farkı ortaya koymaktır. Çalışma fiziksel robot değil, Python ve Streamlit tabanlı bir simülasyondur. Dört yönlü hareket, bilinen hücre haritası ve sanal sensörler kullanılır. Olasılıksal algılama yaklaşımının kuramsal temeli [1] ile ilişkilidir.'''),
        ('II. Sistem mimarisi', '''Algılama: VirtualSensor komşu hücreleri, VirtualLidar duvar yüzeyine uzaklığı ölçer. Karar: Dijkstra veya A* haritadan rota hesaplar; Q-Learning eğitim sonrası Q tablosundan yön seçer. Eylem: MazeEnvironment.move() hareketi doğrular ve konumu günceller. Hız kontrolü: bulanık mantık ileri yöndeki ideal Lidar mesafesinden hız üretir. Bayes ve Kalman izleme ve kestirim sağlar; mevcut bütünleşik uygulamada yön seçimine geri beslenmez.'''),
        ('III. Yöntem', '''A. Ortam ve hareket modeli: Labirent ayrık bir matris olarak temsil edilir. Açık hücre, duvar, başlangıç ve hedef sırasıyla 0, 1, 2 ve 3 ile kodlanır. Ajanın durumu (satır, sütun), eylemleri dört komşu yönüdür. Sınır veya duvar ihlalinde konum değişmez. Geçerli hareketin maliyeti birdir. Sürekli kinematik ve fiziksel motor modeli kullanılmaz.

B. Algılama: İkili sanal sensör hareket öncesinde komşu hücrenin açık (0) veya kapalı (1) olduğunu bildirir. Dört yönlü sanal Lidar ise ilk engelin yüzeyine kadar olan mesafeyi hücre sayımıyla hesaplar [1]. Hücre kenarı 1 m olduğunda bitişik engel 0,5 m uzaklıktadır. Bu model fiziksel lazer taraması değildir.

C. Harita tabanlı planlama: Açık hücreler graf düğümleri, geçerli komşuluklar kenarlardır. Dijkstra [2] en düşük birikmiş maliyetli düğümü genişletir; A* [3] buna Manhattan hedef uzaklığını ekler. Dört yönlü birim maliyetli ortamda Manhattan uzaklığı uygun bir alt sınırdır. Her iki yöntem bilinen haritayı kullanır ve eğitim gerektirmez.

D. Pekiştirmeli öğrenme: Q-Learning [4] konum ve eylem çiftlerinin beklenen indirgenmiş ödüllerini öğrenir. Hedef ödülü +100, geçersiz hareket cezası −10, normal hareket cezası −1 olarak tasarlanmıştır. Eğitim turu hedefte veya 200 denemede sona erer. Konum sıfırlanırken Q tablosu korunur. Eğitimde keşif ve kullanım dengelenir; sabit politika testinde en yüksek Q değerli eylem seçilir. Lidar ölçümleri Q durumuna dahil değildir.

E. Olasılıksal algılama: Gauss gürültüsü ideal Lidar ölçümüne eklenir. Varsayılan standart sapma 0,2 m, uyarı eşiği 1 m, engel ve açık komşu referansları 0,5 ve 1,5 m'dir. Bayes [1], varsayılan %30 önsel engel olasılığını uyarı veya uyarı yokluğu ile günceller. Her yön bağımsız değerlendirilir; sonsal bir sonraki ölçümün önseli yapılmaz.

F. Konum kestirimi: Kalman filtresi [5], hareket modelinden elde edilen konum tahminini gürültülü konum ölçümüyle birleştirir. Kalman kazancı tahmin ve ölçüm belirsizliklerine göre düzeltmeyi ağırlıklandırır. Gerçek, ham ve kestirilen konumlar karşılaştırılır; hata RMSE ile ölçülür.

G. Hız kontrolü: Bulanık mantık [6], ileri yöndeki Lidar mesafesini yakın, orta ve uzak üyeliklerine dönüştürür. Varsayılan mesafe referansları 0,5; 1,5; 2,5 m, hız referansları 0,2; 0,6; 1 m/s'dir. Sugeno [8] ağırlıklı ortalama, Mamdani [7] birleşik çıktı üyelik alanının ağırlık merkezini kullanır. Mamdani hesabı 1001 hız noktasıyla yaklaşık yapılır. 0,5 m ve altında ayrı güvenlik duruşu uygulanır. Kurallar öğrenilmez; deney arayüzünde ayarlanabilir.'''),
        ('IV. Önerilen otonom ajan mimarisi', '''Sistem algılama, karar ve eylem döngüsüne dayanır. Algılama katmanı ikili komşuluk bilgisi ve Lidar mesafesi üretir. Karar katmanında harita tabanlı Dijkstra/A* veya eğitim sonrası Q-Learning politikası alternatif olarak seçilir. Eylem katmanı geçerlilik denetimi yapar ve konumu günceller. Bulanık kontrol, hareket yönündeki ideal Lidar mesafesine göre simülasyon hızını belirler. Gauss/Bayes ve Kalman çıktıları gözlem amaçlıdır; yön seçimine geri beslenmez.

Değişen ortamda uyum, mevcut Q tablosunun yeni engel karşısında sınanması ve aynı tablo üzerinden kontrollü yeniden eğitim uygulanmasıyla değerlendirilir. Bu süreç otomatik çevrimiçi adaptasyon değildir.'''),
        ('V. Deneysel yöntem', '''Aynı başlangıç ve hedef için Dijkstra ve A* rota uzunluğu ve incelenen düğüm sayısı açısından karşılaştırılır. Q-Learning için eğitim ve sabit politika testi ayrılır. Adaptasyon deneyinde ilk haritada 1000 eğitim turu, (2,3) hücresine yeni duvar eklenmesi, eski Q tablosuyla test ve 1000 ek eğitim turundan sonra yeni test uygulanır. Her test en fazla 200 hareket denemesidir. Simülasyon ortamında harita boyutu, duvarlar ve hücre boyutu değiştirilebilir. Tek deney genelleme için yeterli değildir.'''),
        ('VI. Bulgular ve tartışma', '''Aşağıdaki planlama sonuçları rapor açıldığında varsayılan harita üzerinde gerçek algoritma çağrılarıyla hesaplanır. Adaptasyon sonuçları kontrollü yeniden eğitim deneyinin varsayılan haritada otomatik ve bağımsız çalıştırılmasıyla elde edilir. Tek seed kullanılır; sonuçlar önbellekte saklanır. Eğitim süresi ile rota hesaplama süresi farklı ölçütlerdir. Bayes olasılığı gerçek engel etiketiyle, Kalman kestirimi gerçek konumla, bulanık hız ise seçilen mesafe ve kurallarla değerlendirilir.'''),
        ('VII. Sınırlılıklar', '''Harita ve gerçek konum simülasyon tarafından bilinir. Lidar fiziksel lazer modeli değil dört yönlü hücre tabanlı uzaklık ölçümüdür. Q durumu konumdan oluşur; sensör değerleri Q durumuna dahil değildir. Bayes her ölçümde aynı önseli kullanır ve iki referans mesafeyle kalibre edilir. Kalman ve Bayes yön kararına bağlanmamıştır. Bulanık hız fiziksel motor dinamiği yerine animasyon süresini belirler. Yeniden eğitim kullanıcı tarafından başlatılır; otomatik çevrimiçi adaptasyon değildir. Gelecekte sensör tabanlı durum temsili, bilinmeyen harita, kestirim geri beslemesi ve çoklu seed deneyleri araştırılabilir.'''),
        ('VIII. Sonuç', '''Proje, manuel hareketten harita tabanlı otonom planlamaya ve deneyim tabanlı öğrenmeye geçişi gösterir. Q-Learning yön politikasını öğrenirken bulanık mantık önceden tasarlanmış kurallardan hız hesaplar. Belirsizlik ve kestirim yöntemleri algının güvenilirliğini incelemek için kullanılır. Başarı, yalnızca hedefe ulaşma değil, hareket sayısı, engel denemeleri ve değişen ortamda yeniden öğrenme açısından değerlendirilmelidir.'''),
        ('Kaynakça', '[1] S. Thrun, W. Burgard, and D. Fox, Probabilistic Robotics. Cambridge, MA, USA: MIT Press, 2005. https://mitpress.mit.edu/9780262201629/probabilistic-robotics/\n\n[2] E. W. Dijkstra, “A note on two problems in connexion with graphs,” Numerische Mathematik, vol. 1, pp. 269–271, 1959. https://doi.org/10.1007/BF01386390\n\n[3] P. E. Hart, N. J. Nilsson, and B. Raphael, “A formal basis for the heuristic determination of minimum cost paths,” IEEE Trans. Syst. Sci. Cybern., vol. 4, no. 2, pp. 100–107, 1968. https://doi.org/10.1109/TSSC.1968.300136\n\n[4] C. J. C. H. Watkins and P. Dayan, “Q-learning,” Machine Learning, vol. 8, pp. 279–292, 1992. https://doi.org/10.1007/BF00992698\n\n[5] R. E. Kalman, “A new approach to linear filtering and prediction problems,” J. Basic Eng., vol. 82, no. 1, pp. 35–45, 1960. https://doi.org/10.1115/1.3662552\n\n[6] L. A. Zadeh, “Fuzzy sets,” Information and Control, vol. 8, no. 3, pp. 338–353, 1965. https://doi.org/10.1016/S0019-9958(65)90241-X\n\n[7] E. H. Mamdani and S. Assilian, “An experiment in linguistic synthesis with a fuzzy logic controller,” Int. J. Man-Mach. Stud., vol. 7, no. 1, pp. 1–13, 1975. https://doi.org/10.1016/S0020-7373(75)80002-2\n\n[8] T. Takagi and M. Sugeno, “Fuzzy identification of systems and its applications to modeling and control,” IEEE Trans. Syst. Man Cybern., vol. SMC-15, no. 1, pp. 116–132, 1985. https://doi.org/10.1109/TSMC.1985.6313399')]
    env=MazeEnvironment(); results=[]
    for name,cls in [('Dijkstra',Dijkstra),('A*',AStar)]:
        alg=cls(env); path=alg.find_path(env.start,env.goal)
        results.append({'Yöntem':name,'Adım':len(path)-1 if path else None,'İncelenen düğüm':alg.visited_count,'Başarı':'Evet' if path else 'Hayır'})
    adaptation=report_adaptation()
    figures=report_figures()
    report_parts=['# Kendi Kendine Öğrenen Otonom Labirent Ajanı: Yol Planlama, Pekiştirmeli Öğrenme, Olasılıksal Algılama ve Bulanık Mantık', 'Mansur Emin Kaya\nYapay Zeka ve Veri Mühendisliği Anabilim Dalı, Fen Bilimleri Enstitüsü\nKaradeniz Teknik Üniversitesi, Trabzon, Türkiye\nÖğrenci No: 460936 · Otonom Zeki Sistemler\nDers Sorumlusu: Dr. Öğr. Üyesi Ercüment Öztürk']
    for heading,body in sections:
        st.subheader(heading); st.markdown(body)
        report_parts.extend(['## '+heading,body])
        if heading == 'Kaynakça':
            st.markdown('[1] [Google Scholar](https://scholar.google.com/scholar?q=Probabilistic+Robotics) · [Yayın bağlantısı](https://mitpress.mit.edu/9780262201629/probabilistic-robotics/)')
            st.markdown('[2] [Google Scholar](https://scholar.google.com/scholar?q=A+note+on+two+problems+in+connexion+with+graphs) · [Yayın bağlantısı](https://doi.org/10.1007/BF01386390)')
            st.markdown('[3] [Google Scholar](https://scholar.google.com/scholar?q=A+formal+basis+for+the+heuristic+determination+of+minimum+cost+paths) · [Yayın bağlantısı](https://doi.org/10.1109/TSSC.1968.300136)')
            st.markdown('[4] [Google Scholar](https://scholar.google.com/scholar?q=Q-learning+Watkins+Dayan) · [Yayın bağlantısı](https://doi.org/10.1007/BF00992698)')
            st.markdown('[5] [Google Scholar](https://scholar.google.com/scholar?q=A+new+approach+to+linear+filtering+and+prediction+problems) · [Yayın bağlantısı](https://doi.org/10.1115/1.3662552)')
            st.markdown('[6] [Google Scholar](https://scholar.google.com/scholar?q=Fuzzy+sets+Zadeh+1965) · [Yayın bağlantısı](https://doi.org/10.1016/S0019-9958(65)90241-X)')
            st.markdown('[7] [Google Scholar](https://scholar.google.com/scholar?q=An+experiment+in+linguistic+synthesis+with+a+fuzzy+logic+controller) · [Yayın bağlantısı](https://doi.org/10.1016/S0020-7373(75)80002-2)')
            st.markdown('[8] [Google Scholar](https://scholar.google.com/scholar?q=Fuzzy+identification+of+systems+and+its+applications+to+modeling+and+control) · [Yayın bağlantısı](https://doi.org/10.1109/TSMC.1985.6313399)')
        if heading == 'Özet':
            keywords = 'Anahtar kelimeler — Otonom ajan, Q-Learning, A*, Lidar, Bayes, Kalman filtresi, bulanık mantık.'
            st.markdown(keywords); report_parts.append(keywords)
        if heading.startswith('II.'):
            st.code('Ortam → Sanal sensör / Lidar → Karar algoritması → Hareket → Yeni durum\n                 ├─ Gauss / Bayes: engel olasılığı\n                 ├─ Kalman: konum kestirimi\n                 └─ Bulanık mantık: hız kontrolü',language='text')
        if heading.startswith('II.'):
            st.image(figures['lidar'][0],caption=figures['lidar'][1]); report_parts.append('@FIG:lidar')
        if heading.startswith('III.'):
            for label,formula in [('Lidar',r'd=(k-0.5)L'),('A*',r'f(n)=g(n)+h(n)'),('Q-Learning',r'Q(s,a)\leftarrow Q(s,a)+\alpha[r+\gamma\max_{a\prime}Q(s\prime,a\prime)-Q(s,a)]'),('Bayes',r'P(A|B)=\frac{P(B|A)P(A)}{P(B)}'),('Sugeno',r'v=\frac{\sum_i w_i v_i}{\sum_i w_i}'),('Mamdani',r'v=\frac{\sum_i v_i\mu(v_i)}{\sum_i\mu(v_i)}')]:
                st.markdown('**'+label+'**'); st.latex(formula); report_parts.append(label+': '+{'Lidar':'d = (k − 0,5) × L','A*':'f(n) = g(n) + h(n)','Q-Learning':'Q(s,a) ← Q(s,a) + α[r + γ max Q(s′,a′) − Q(s,a)]','Bayes':'P(A|B) = P(B|A) × P(A) / P(B)','Sugeno':'v = Σ(wᵢ × vᵢ) / Σwᵢ','Mamdani':'v = Σ(vᵢ × μ(vᵢ)) / Σμ(vᵢ)'}[label])
            st.caption('Q-Learning terminal durumda gelecek ödül terimini sıfır alır. Mamdani ağırlık merkezi 1001 hız noktasıyla yaklaşık hesaplanır.')
        if heading.startswith('VI.'):
            st.dataframe(results,hide_index=True,use_container_width=True); report_parts.append(str(results))
            if adaptation:
                rows=[{'Aşama':label,'Başarı':'Evet' if r[2] else 'Hayır','Deneme':len(r[0])-1,'Engel':r[1]} for label,r in zip(['İlk eğitim','Yeni duvar / eski Q','Yeni duvar / yeniden eğitim'],adaptation[2])]
                st.dataframe(rows,hide_index=True,use_container_width=True); report_parts.append(str(rows))
                summary = "Adaptasyon deneyi: " + "; ".join(f"{r['Aşama']}: başarı {r['Başarı']}, {r['Deneme']} hareket denemesi, {r['Engel']} engel denemesi" for r in rows) + ". Tek seed, 1000 ilk ve 1000 ek eğitim turu; test başına en fazla 200 deneme."
                st.write(summary); report_parts.append(summary)
            for key in ['routes','adapt','learning','bayes','kalman','fuzzy']:
                st.image(figures[key][0],caption=figures[key][1]); report_parts.append('@FIG:'+key)

    st.download_button('Raporu indir (Markdown)',data='\n\n'.join(figures[p[5:]][1] if p.startswith('@FIG:') else p for p in report_parts),file_name='Otonom_Labirent_Proje_Raporu.md',mime='text/markdown',key='academic_report_download')
    st.download_button('Raporu indir (PDF)', data=academic_report_pdf(report_parts,figures), file_name='Otonom_Labirent_IEEE_Raporu.pdf', mime='application/pdf', key='academic_report_pdf_download')


st.title('Kendi Kendine Öğrenen Otonom Labirent Ajanı')

tabs=st.tabs(['Giriş']+[f'Hafta {n:02d}' for n in range(1,11)]+['Tüm Çalışan Proje','Farklı Testler','Proje Sunumu ve Raporu'])
with tabs[0]: introduction()
for n in range(1,11):
    with tabs[n]: lesson(n)
with tabs[11]: full_project()
with tabs[12]: tests()

with tabs[13]: project_report()
