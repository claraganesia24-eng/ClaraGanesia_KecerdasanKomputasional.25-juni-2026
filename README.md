# Implementasi Q-Learning pada FrozenLake
### Tugas Kecerdasan Komputasional — Week 12
### Link full code: https://colab.research.google.com/drive/1bmh0d8T7wVD3H1iQTAwutF2tjKTZBnqX#scrollTo=GKZxgmitU7Rh
### Nama: Clara Ganesia_202412020_Teknik Informatika

---

## Deskripsi Proyek
    Proyek ini mengimplementasikan algoritma **Q-Learning** — salah satu teknik dasar dalam **Reinforcement Learning (RL)** — untuk melatih sebuah agent agar mampu menemukan jalur optimal di dalam environment **FrozenLake-v1** dari    
    library [Gymnasium](https://gymnasium.farama.org/). Agent belajar dari pengalaman berulang selama **2000 episode** tanpa diajarkan secara eksplisit, melainkan hanya melalui sinyal **reward** dari lingkungan.

## Tujuan Pembelajaran
    Tujuan dari proyek ini adalah memahami konsep Agent, State, Action, dan Reward dalam Reinforcement Learning, menerapkan algoritma Q-Learning dengan Q-Table, serta mengamati proses pembelajaran agent dalam mencari jalur terbaik menuju
    goal.

## Environment FrozenLake
   FrozenLake adalah grid 4×4 di mana agent harus berjalan dari titik **Start (S)** menuju **Goal (G)** tanpa terjatuh ke dalam **Hole (H)**.

```
S F F F      S = Start  (aman)
F H F H      F = Frozen (aman)
F F F H      H = Hole   (jatuh = gagal)
H F F G      G = Goal   (berhasil!)
```

Environment ini memiliki 16 state yang merepresentasikan setiap posisi dalam grid, dan 4 action yang bisa dilakukan agent yaitu bergerak ke Kiri, Kanan, Atas, dan Bawah. Parameter `is_slippery=False` digunakan agar pergerakan agent bersifat deterministik dan tidak tergelincir secara acak.

---

## Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/username/q-learning-frozenlake.git
cd q-learning-frozenlake
```

### 2. Buat Virtual Environment (opsional tapi disarankan)

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Dependensi

```bash
pip install gymnasium numpy matplotlib
```

**`requirements.txt`:**
```
gymnasium==1.3.0
numpy>=1.21.0
matplotlib>=3.5.0
```

---

## Struktur Proyek

```
q-learning-frozenlake/
│
├── 📓 Tugas_KC_Week12.ipynb     # Notebook utama (source code lengkap)
├── 📄 README.md                 # Dokumentasi proyek ini
└── 📋 requirements.txt          # Daftar dependensi
```

---

## Kode & Penjelasan

### Langkah 1 — Install Library

```python
!pip install gymnasium
```

```
Requirement already satisfied: gymnasium in /usr/local/lib/python3.12/dist-packages (1.3.0)
Requirement already satisfied: numpy>=1.21.0 ...
```

> Library `gymnasium` (fork resmi dari OpenAI Gym) digunakan sebagai environment simulasi Reinforcement Learning. Library ini menyediakan berbagai environment siap pakai termasuk FrozenLake yang digunakan pada proyek ini.

---

### Langkah 2 — Import Library

```python
import numpy as np
import gymnasium as gym
import random
import matplotlib.pyplot as plt
```

> Empat library diimport pada langkah ini. `numpy` digunakan untuk operasi matriks pada Q-Table, `gymnasium` menyediakan environment FrozenLake, `random` digunakan untuk menghasilkan angka acak dalam proses eksplorasi, dan `matplotlib` digunakan untuk memvisualisasikan grafik reward hasil training.

---

### Langkah 3 — Membuat Environment

```python
env = gym.make("FrozenLake-v1", is_slippery=False)

print("Jumlah State :", env.observation_space.n)
print("Jumlah Action :", env.action_space.n)
```

```
Jumlah State : 16
Jumlah Action : 4
```

> Environment FrozenLake-v1 dibuat dengan parameter `is_slippery=False` agar pergerakan agent bersifat deterministik. Dari output terlihat bahwa environment ini memiliki 16 state (posisi dalam grid 4×4) dan 4 action yang tersedia (Kiri, Bawah, Kanan, Atas).

---

### Langkah 4 — Inisialisasi Q-Table

```python
state_size = env.observation_space.n   # 16
action_size = env.action_space.n       # 4

q_table = np.zeros((state_size, action_size))

print(q_table)
```

```
[[0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]]
```

> Q-Table berukuran 16×4 diinisialisasi dengan semua nilai nol. Setiap baris mewakili satu state, dan setiap kolom mewakili satu action. Nilai dalam setiap sel `Q[s][a]` akan diperbarui selama training untuk mencerminkan seberapa baik action `a` jika diambil dari state `s`. Semakin tinggi nilainya, semakin baik action tersebut untuk dipilih.

---

### Langkah 5 — Parameter Q-Learning

```python
alpha = 0.8       # learning rate
gamma = 0.95      # discount factor
epsilon = 1.0     # exploration rate

epsilon_decay = 0.995
min_epsilon = 0.01

episodes = 2000
max_steps = 100
```

> Terdapat beberapa parameter penting yang digunakan. `alpha` (Learning Rate) bernilai 0.8 mengontrol seberapa cepat Q-Table diperbarui dari informasi baru. `gamma` (Discount Factor) bernilai 0.95 menentukan seberapa besar agent menghargai reward di masa depan. `epsilon` dimulai dari 1.0 dan akan berkurang setiap episode sebesar faktor 0.995 hingga mencapai nilai minimum 0.01, yang mengatur keseimbangan antara eksplorasi dan eksploitasi. Training dilakukan selama 2000 episode dengan maksimum 100 langkah per episode.

---

### Langkah 6 — Training Q-Learning

```python
rewards = []

for episode in range(episodes):

    state, info = env.reset()
    total_reward = 0

    for step in range(max_steps):

        # Exploration vs Exploitation
        if random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()    # Eksplorasi: pilih acak
        else:
            action = np.argmax(q_table[state])    # Eksploitasi: pilih terbaik

        next_state, reward, terminated, truncated, info = env.step(action)

        # Update Q-Table (Bellman Equation)
        q_table[state, action] = q_table[state, action] + alpha * (
            reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
        )

        state = next_state
        total_reward += reward

        if terminated or truncated:
            break

    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    rewards.append(total_reward)

print("Training selesai!")
```

```
Training selesai!
```

> Ini adalah inti dari algoritma Q-Learning. Setiap episode dimulai dengan mereset environment ke posisi awal. Pada setiap langkah, agent memilih action secara acak (eksplorasi) jika angka random lebih kecil dari epsilon, atau memilih action dengan Q-value tertinggi (eksploitasi) jika sebaliknya. Setelah action diambil, Q-Table diperbarui menggunakan **Bellman Equation**: `Q(s,a) ← Q(s,a) + α * [r + γ * max Q(s') - Q(s,a)]`. Nilai epsilon dikurangi setiap akhir episode sehingga agent semakin banyak mengeksploitasi pengetahuannya seiring berjalannya training.

---

### Langkah 7 — Menampilkan Q-Table

```python
print("Q-Table Hasil Training")
print(q_table)
```

```
Q-Table Hasil Training
[[0.73509189 0.77378094 0.6983373  0.73509189]   ← State 0  (S - Start)
 [0.73509189 0.         0.65556553 0.6979041 ]   ← State 1
 [0.69721996 0.         0.         0.        ]   ← State 2
 [0.         0.         0.         0.        ]   ← State 3
 [0.77378094 0.81450625 0.         0.73509189]   ← State 4
 [0.         0.         0.         0.        ]   ← State 5  (H - Hole)
 [0.         0.         0.         0.        ]   ← State 6
 [0.         0.         0.         0.        ]   ← State 7  (H - Hole)
 [0.81450625 0.         0.857375   0.77378094]   ← State 8
 [0.81450625 0.9025     0.9025     0.        ]   ← State 9
 [0.6859     0.95       0.         0.        ]   ← State 10
 [0.         0.         0.         0.        ]   ← State 11 (H - Hole)
 [0.         0.         0.         0.        ]   ← State 12 (H - Hole)
 [0.         0.9025     0.95       0.857375  ]   ← State 13
 [0.9025     0.95       1.         0.9025    ]   ← State 14 ⭐ Q-max = 1.0
 [0.         0.         0.         0.        ]   ← State 15 (G - Goal)
```

> Setelah training, Q-Table sudah terisi dengan nilai yang bermakna. State-state yang merupakan Hole (5, 7, 11, 12) memiliki semua nilai 0 karena agent tidak pernah melanjutkan dari state tersebut. State 14 memiliki Q-value tertinggi yaitu **1.0** pada action `Right` (index 2), yang merupakan langkah tepat menuju Goal. Nilai-nilai ini mencerminkan pengetahuan yang telah dibangun agent selama 2000 episode training.

---

### Langkah 8 — Visualisasi Reward

```python
plt.figure(figsize=(10, 5))
plt.plot(rewards)
plt.title("Reward per Episode")
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.grid(True)
plt.show()
```

> Grafik menampilkan reward (bernilai 0 atau 1) untuk setiap episode dari 2000 episode training. Pada episode awal, reward mayoritas bernilai 0 karena agent masih bereksplorasi secara acak dan jarang mencapai Goal. Seiring bertambahnya episode dan semakin kecilnya nilai epsilon, frekuensi reward = 1 meningkat secara signifikan, menandakan agent semakin mampu mencapai Goal secara konsisten.

---

### Langkah 9 — Testing Agent

```python
env = gym.make("FrozenLake-v1", render_mode="ansi", is_slippery=False)

state, info = env.reset()
done = False
total_reward = 0

while not done:
    action = np.argmax(q_table[state])
    state, reward, terminated, truncated, info = env.step(action)
    print(env.render())
    total_reward += reward
    done = terminated or truncated

print("Total Reward:", total_reward)
```

```
  (Down)         (Down)         (Right)
S F F F         S F F F         S F F F
[F]H F H         F H F H         F H F H
 F F F H        [F]F F H         F[F]F H
 H F F G         H F F G         H F F G

  (Down)         (Right)        (Right) ✅
S F F F         S F F F         S F F F
 F H F H         F H F H         F H F H
 F F F H         F F F H         F F F H
 H[F]F G         H F[F]G         H F F[G]

Total Reward: 1
```

> Pada fase testing, agent sepenuhnya mengandalkan Q-Table tanpa eksplorasi untuk memilih action terbaik di setiap state. Agent berhasil menyelesaikan FrozenLake hanya dalam **6 langkah optimal**: Bawah → Bawah → Kanan → Bawah → Kanan → Kanan, dan meraih **Total Reward = 1** yang berarti berhasil mencapai Goal tanpa jatuh ke Hole.

---

## Hasil Training

Setelah 2000 episode training, agent berhasil membangun Q-Table yang lengkap dengan Q-value tertinggi sebesar **1.0** pada State 14 action Right. Epsilon turun dari 1.0 menjadi 0.01, menandakan agent sudah dominan mengeksploitasi pengetahuannya. Saat testing, agent mampu menyelesaikan FrozenLake dalam 6 langkah optimal dengan Total Reward = 1.

---

## ❓ Pertanyaan & Jawaban

### 1. Apa yang dimaksud dengan State, Action, dan Reward dalam Reinforcement Learning?

**State (S)** adalah representasi kondisi lingkungan yang sedang diamati oleh agent pada suatu titik waktu. Dalam FrozenLake, terdapat 16 state yang merepresentasikan 16 posisi dalam grid 4×4. Agent selalu mengetahui sedang berada di state mana sebelum mengambil keputusan.

**Action (A)** adalah pilihan tindakan yang dapat dilakukan agent dari state tertentu. Dalam FrozenLake tersedia 4 action yaitu bergerak ke Kiri (0), Bawah (1), Kanan (2), dan Atas (3). Agent memilih satu action di setiap langkah berdasarkan kebijakan yang sedang dipelajari.

**Reward (R)** adalah sinyal umpan balik numerik dari lingkungan setelah agent melakukan suatu action. Dalam FrozenLake, reward bernilai 1 jika agent berhasil mencapai Goal, dan 0 jika agent berada di kotak biasa atau jatuh ke Hole. Ketiga elemen ini membentuk siklus inti RL: agent mengamati State → memilih Action → menerima Reward → belajar dari feedback tersebut.

---

### 2. Apa fungsi dari Learning Rate (α)?

Learning Rate (α = 0.8) mengontrol seberapa besar nilai Q lama digantikan oleh informasi baru dalam setiap update Q-Table. Dalam rumus `Q(s,a) = Q(s,a) + α * (target - Q(s,a))`, nilai α menentukan proporsi pembaruan yang terjadi. Dengan α = 0.8, sebesar 80% bobot diberikan pada informasi baru dan 20% mempertahankan nilai Q yang lama. Jika α mendekati 1, agent belajar sangat cepat namun berisiko tidak stabil karena terlalu mudah "melupakan" pengalaman sebelumnya. Sebaliknya, jika α mendekati 0, perubahan Q-Table sangat kecil dan agent belajar sangat lambat. Nilai α = 0.8 dipilih agar agent belajar cepat namun tetap stabil dalam environment deterministik ini.

---

### 3. Apa fungsi dari Discount Factor (γ)?

Discount Factor (γ = 0.95) menentukan seberapa besar agent menghargai reward di masa depan dibandingkan reward yang diterima saat ini. Dalam rumus `target = reward + γ * max Q(next_state)`, nilai γ menjadi pengali untuk Q-value di state berikutnya. Dengan γ = 0.95, reward di langkah berikutnya dihargai sebesar 95% dari nilainya. Jika γ mendekati 1, agent sangat berorientasi pada reward jangka panjang (far-sighted) dan berusaha merencanakan jalur yang optimal secara keseluruhan. Jika γ mendekati 0, agent hanya peduli pada reward yang langsung diterima (short-sighted). Nilai γ = 0.95 sangat tepat untuk FrozenLake karena goal berada jauh dari posisi start dan agent perlu merencanakan jalur yang terdiri dari banyak langkah.

---

### 4. Mengapa digunakan metode Exploration dan Exploitation?

Exploration dan Exploitation digunakan untuk menyelesaikan dilema mendasar dalam Reinforcement Learning. Jika agent hanya melakukan **exploitation**, ia akan selalu memilih action terbaik berdasarkan pengetahuan awal yang sangat terbatas, sehingga bisa terjebak pada strategi suboptimal dan tidak pernah menemukan jalur yang lebih baik. Sebaliknya, jika agent hanya melakukan **exploration**, ia akan terus bergerak acak tanpa pernah memanfaatkan pengetahuan yang sudah dibangun.

Strategi yang digunakan adalah **Epsilon-Greedy dengan Epsilon Decay**. Pada awal training dengan epsilon = 1.0, agent bergerak sepenuhnya acak untuk menjelajahi semua kemungkinan state dan action. Setiap episode, epsilon dikalikan 0.995 sehingga berkurang perlahan. Menjelang akhir training dengan epsilon = 0.01, agent hampir selalu memilih action terbaik dari Q-Table yang sudah terbentuk. Kombinasi ini memastikan agent cukup menjelajahi lingkungan di awal, lalu semakin mengeksploitasi pengetahuannya seiring berjalannya training.

---

### 5. Bagaimana perubahan nilai reward setelah training 2000 episode?

Sebelum training dimulai, seluruh Q-Table bernilai 0 dan agent bergerak sepenuhnya acak, sehingga reward hampir selalu 0 karena sangat jarang mencapai Goal secara kebetulan.

Pada episode-episode awal (1–200), epsilon masih tinggi sehingga agent dominan bereksplorasi secara acak. Reward = 1 sangat jarang muncul. Memasuki episode pertengahan (200–1000), Q-Table mulai terisi dengan nilai yang bermakna dan reward = 1 mulai muncul sesekali seiring agent mulai menemukan jalur menuju Goal. Pada episode akhir (1000–2000), epsilon sudah sangat kecil dan agent semakin konsisten memilih action terbaik, sehingga frekuensi reward = 1 meningkat signifikan.

Setelah training selesai, hasil testing menunjukkan **Total Reward = 1** dengan agent berhasil mencapai Goal dalam 6 langkah optimal. Q-value tertinggi mencapai **1.0 di State 14** yang merupakan posisi tepat sebelum Goal. Grafik reward secara keseluruhan menunjukkan pola naik dari dominan 0 di awal menuju konsisten 1 di akhir, membuktikan bahwa Q-Learning berhasil membuat agent belajar secara mandiri hanya dari sinyal reward lingkungan.

---

## Tugas Lanjutan — Q-Learning pada Taxi-v4

### Deskripsi

Tugas lanjutan memodifikasi program Q-Learning untuk menggunakan environment **Taxi-v4**, menampilkan rata-rata reward setiap 100 episode, dan membandingkan hasil training pada 1000, 2000, dan 5000 episode.

**Catatan Penting:** Soal tugas meminta `Taxi-v3`, namun versi tersebut sudah **deprecated** pada Gymnasium terbaru dan akan memunculkan error `DeprecatedEnv`. Solusinya adalah mengganti dengan `Taxi-v4` yang merupakan versi terbaru dengan spesifikasi yang sama persis. Ganti baris `gym.make("Taxi-v3")` menjadi `gym.make("Taxi-v4")`.

---

### Langkah 1 — Setup Environment Taxi-v4

```python
import numpy as np
import gymnasium as gym
import random
import matplotlib.pyplot as plt

# Gunakan Taxi-v4, bukan Taxi-v3 (sudah deprecated)
env = gym.make("Taxi-v4")

state_size  = env.observation_space.n
action_size = env.action_space.n

print("Jumlah State :", state_size)
print("Jumlah Action:", action_size)
```

```
Jumlah State : 500
Jumlah Action: 6
```

> Taxi-v4 memiliki 500 state yang berasal dari kombinasi 25 posisi taksi, 5 lokasi penumpang, dan 4 tujuan pengantaran. Tersedia 6 action yaitu bergerak ke Utara, Selatan, Timur, Barat, Pickup (menjemput penumpang), dan Dropoff (menurunkan penumpang). Environment ini jauh lebih kompleks dibanding FrozenLake sehingga membutuhkan lebih banyak episode training.

---

### Langkah 2 — Parameter Q-Learning

```python
alpha         = 0.8
gamma         = 0.95
min_epsilon   = 0.01
epsilon_decay = 0.995
max_steps     = 200

episode_counts = [1000, 2000, 5000]
results        = {}
```

> Parameter dasar tetap sama dengan FrozenLake. `max_steps` dinaikkan menjadi 200 karena Taxi-v4 membutuhkan lebih banyak langkah untuk menyelesaikan satu episode (menjemput lalu mengantarkan penumpang ke tujuan yang benar).

---

### Langkah 3 — Training untuk 1000, 2000, dan 5000 Episode

```python
for episodes in episode_counts:
    q_table = np.zeros((state_size, action_size))
    epsilon  = 1.0
    rewards  = []
    avg_rewards_per_100 = []

    for episode in range(episodes):
        state, info = env.reset()
        total_reward = 0

        for step in range(max_steps):

            # Exploration vs Exploitation
            if random.uniform(0, 1) < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])

            next_state, reward, terminated, truncated, info = env.step(action)

            # Update Q-Table (Bellman Equation)
            q_table[state, action] = q_table[state, action] + alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
            )

            state = next_state
            total_reward += reward

            if terminated or truncated:
                break

        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        rewards.append(total_reward)

        # Tampilkan rata-rata reward setiap 100 episode
        if (episode + 1) % 100 == 0:
            avg = np.mean(rewards[-100:])
            avg_rewards_per_100.append(avg)
            print(f"[{episodes} ep] Episode {episode+1:>4} | Avg Reward: {avg:.2f}")

    results[episodes] = {
        "rewards"     : rewards,
        "avg_per_100" : avg_rewards_per_100,
        "q_table"     : q_table
    }

print("Semua training selesai!")
```

```
[1000 ep] Episode  100 | Avg Reward: -600.45
[1000 ep] Episode  200 | Avg Reward: -174.55
[1000 ep] Episode  300 | Avg Reward:  -38.58
[1000 ep] Episode  400 | Avg Reward:   -9.85
[1000 ep] Episode  500 | Avg Reward:    0.34
[1000 ep] Episode  600 | Avg Reward:    4.79
[1000 ep] Episode  700 | Avg Reward:    4.97
[1000 ep] Episode  800 | Avg Reward:    5.85
[1000 ep] Episode  900 | Avg Reward:    7.18
[1000 ep] Episode 1000 | Avg Reward:    7.31
...
[2000 ep] Episode 1000 | Avg Reward:    7.33
[2000 ep] Episode 2000 | Avg Reward:    7.19
...
[5000 ep] Episode 1000 | Avg Reward:    7.22
[5000 ep] Episode 5000 | Avg Reward:    7.64

Semua training selesai!
```

> Pola perubahan reward sangat jelas terlihat di setiap sesi training. Pada 100 episode pertama, rata-rata reward sangat negatif (sekitar -600) karena agent bergerak sepenuhnya acak dan sering melakukan Pickup atau Dropoff di lokasi yang salah, yang memberi penalti besar. Mulai episode 400–500, reward mulai mendekati 0 lalu naik ke kisaran positif 5–7, menandakan agent sudah mulai berhasil mengantarkan penumpang ke tujuan yang benar.

---

### Langkah 4 — Visualisasi Perbandingan

```python
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Q-Learning pada Taxi-v4 — Perbandingan Episode", fontsize=13, fontweight='bold')

# Grafik 1: Reward per episode
for ep in episode_counts:
    axes[0].plot(results[ep]["rewards"], alpha=0.4, label=f"{ep} episodes")
axes[0].set_title("Reward per Episode")
axes[0].set_xlabel("Episode")
axes[0].set_ylabel("Total Reward")
axes[0].legend()
axes[0].grid(True)

# Grafik 2: Rata-rata reward per 100 episode
for ep in episode_counts:
    x = [i * 100 for i in range(1, len(results[ep]["avg_per_100"]) + 1)]
    axes[1].plot(x, results[ep]["avg_per_100"], marker='o', markersize=3, label=f"{ep} episodes")
axes[1].set_title("Rata-rata Reward per 100 Episode")
axes[1].set_xlabel("Episode")
axes[1].set_ylabel("Rata-rata Reward")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("taxi_reward_comparison.png", dpi=150)
plt.show()
```

> Grafik kiri menampilkan reward mentah per episode untuk ketiga variasi, sementara grafik kanan menampilkan rata-rata per 100 episode yang lebih halus dan mudah dibandingkan.

---

### Perbandingan Hasil Training

Training **1000 episode** menghasilkan rata-rata reward pada 100 episode terakhir sebesar **7.31**. Meskipun agent sudah mampu mengantarkan penumpang, Q-Table belum sepenuhnya matang karena waktu training yang terbatas. Kurva reward masih cenderung naik saat training dihentikan, yang menandakan agent sebenarnya masih bisa berkembang lebih jauh jika diberi lebih banyak episode.

Training **2000 episode** menghasilkan rata-rata reward akhir sebesar **7.19** dengan nilai tertinggi mencapai **7.84**. Q-Table sudah lebih matang dan agent lebih stabil. Rata-rata reward tertinggi yang lebih baik dibanding 1000 episode menunjukkan bahwa agent sempat mencapai performa puncak yang lebih tinggi sebelum sedikit turun di episode akhir akibat epsilon yang sudah sangat kecil.

Training **5000 episode** menghasilkan rata-rata reward akhir sebesar **7.64** dengan nilai tertinggi **7.91**. Ini adalah hasil terbaik di antara ketiganya. Dengan jumlah episode yang jauh lebih banyak, Q-Table memiliki cukup waktu untuk mengeksplorasi hampir semua kombinasi state-action dari 500 state yang ada, sehingga menghasilkan kebijakan yang paling optimal dan konsisten.

Kesimpulannya, semakin banyak episode training maka Q-Table semakin matang dan agent semakin konsisten dalam menyelesaikan tugas pengantaran penumpang. Namun perlu diperhatikan bahwa peningkatan dari 2000 ke 5000 episode tidak sebesar dari 1000 ke 2000 episode, yang menunjukkan adanya titik di mana tambahan episode memberikan manfaat yang semakin kecil (diminishing returns).

---

