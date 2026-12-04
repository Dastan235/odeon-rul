# ODEon — MVP: мониторинг парка двигателей
# Физически-информированная нейросеть (Neural ODE с законом износа) прогнозирует момент отказа
# по нерегулярным замерам датчиков. Модель обучена в ноутбуке RUL_PhysicsODE_CMAPSS_v5.
# Один и тот же файл запускается в Hugging Face Space и в Colab.

try:                      # на ZeroGPU пакет spaces должен импортироваться до torch
    import spaces
except ImportError:
    spaces = None

import os, io, sys, copy, html, zipfile, urllib.request
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from matplotlib.figure import Figure
import gradio as gr

SEED = 42
device = torch.device('cpu')   # модель маленькая — считаем на CPU, GPU не нужен
torch.set_grad_enabled(False)

if spaces is not None:
    @spaces.GPU(duration=10)
    def _gpu_placeholder():
        """Пустая функция: ZeroGPU требует хотя бы одну. Приложение её не вызывает."""
        return None

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- данные
DATA_DIR = os.environ.get('ODEON_DATA_DIR', os.path.join(HERE, 'data'))
FILES = ['train_FD001.txt', 'test_FD001.txt']
MIRROR_URL = 'https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/'
NASA_URL = 'https://data.nasa.gov/docs/legacy/CMAPSSData.zip'

def have_files():
    return all(os.path.exists(os.path.join(DATA_DIR, f)) for f in FILES)

def http_get(url, timeout=120):
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def extract_zip(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if base in FILES:
                with open(os.path.join(DATA_DIR, base), 'wb') as f:
                    f.write(z.read(name))
            elif name.lower().endswith('.zip'):
                extract_zip(z.read(name))

if not have_files():      # в Space данные лежат в репозитории; скачиваем, только если их нет
    os.makedirs(DATA_DIR, exist_ok=True)
    for source, fn in [('GitHub', lambda: [open(os.path.join(DATA_DIR, f), 'wb').write(http_get(MIRROR_URL + f)) for f in FILES]),
                       ('NASA', lambda: extract_zip(http_get(NASA_URL)))]:
        if have_files():
            break
        try:
            print('Скачиваю данные:', source); fn()
        except Exception as ex:
            print('  не получилось:', ex)
assert have_files(), 'Нет данных NASA C-MAPSS'

COLS = ['unit', 'cycle', 'set1', 'set2', 'set3'] + [f's{i}' for i in range(1, 22)]
read_table = lambda name: pd.read_csv(os.path.join(DATA_DIR, name), sep=r'\s+', header=None, names=COLS)
train_df, test_df = read_table('train_FD001.txt'), read_table('test_FD001.txt')

# Те же датчики, то же разбиение и те же масштабы, что при обучении
stds = train_df[[f's{i}' for i in range(1, 22)]].std()
SENSORS = [s for s in stds.index if stds[s] > 1e-2]
units = train_df.unit.unique()
val_units = np.sort(np.random.default_rng(SEED).choice(units, size=20, replace=False))
tr_units = np.setdiff1d(units, val_units)
s_min = train_df[train_df.unit.isin(tr_units)][SENSORS].min().values
s_max = train_df[train_df.unit.isin(tr_units)][SENSORS].max().values

def normalize_values(arr):
    return ((np.asarray(arr, dtype=np.float64) - s_min) / (s_max - s_min + 1e-9)).astype(np.float32)

val_arrays = {int(u): normalize_values(train_df[train_df.unit == u][SENSORS].values) for u in val_units}

# ---------------------------------------------------------------- модель (как в ноутбуке v4/v5)
K = 30; L_MAX = 120; RUL_CAP = 125
D0_EPS = 0.01; LOGC0 = -3.5; TAU = 0.05; D_MAX = 2.0
DT_FUT = 2.0; TRAIN_STEPS = 70; PAST_DT = 2.0; PAST_STEPS = int(L_MAX / PAST_DT); ZDIM = 4

def rk4_path(f, D, n_steps, dt):
    path = [D]
    for _ in range(n_steps):
        k1 = f(D); k2 = f(D + 0.5 * dt * k1); k3 = f(D + 0.5 * dt * k2); k4 = f(D + dt * k3)
        D = torch.clamp(D + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), min=0.0, max=D_MAX)
        path.append(D)
    return torch.stack(path, dim=1)

def dt_feature(tau):
    return (torch.diff(tau, dim=1, prepend=tau[:, :1]) / 10.0).unsqueeze(-1)

def interp(grid, idx):
    i0 = idx.floor().long().clamp(0, grid.shape[1] - 2)
    w = (idx - i0.float()).clamp(0.0, 1.0)
    return grid.gather(1, i0) * (1 - w) + grid.gather(1, i0 + 1) * w

class Encoder(nn.Module):
    def __init__(self, n_in, latent, hid=64):
        super().__init__()
        self.gru = nn.GRU(n_in, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hid, 2 * latent)
    def forward(self, x):
        h, _ = self.gru(x)
        mu, logvar = self.head(h[:, -1]).chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 4.0)

class DegradationODE(nn.Module):
    def __init__(self, zdim=ZDIM, hid=32):
        super().__init__()
        self.m_raw = nn.Parameter(torch.tensor(0.0))
        self.corr = nn.Sequential(nn.Linear(1 + zdim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))
    @property
    def m(self):
        return 1.0 + 3.0 * torch.sigmoid(self.m_raw)
    def forward(self, D, logC, z, load=1.0):
        Dc = D.clamp(min=0.0)
        phys = torch.exp(logC) * (Dc + D0_EPS) ** self.m * load ** self.m
        corr = 1.0 + 0.5 * torch.tanh(self.corr(torch.cat([Dc.unsqueeze(-1), z], dim=-1)).squeeze(-1))
        return phys * corr

class PhysicsRUL(nn.Module):
    def __init__(self, n_sensors, zdim=ZDIM):
        super().__init__()
        self.enc = Encoder(n_sensors + 1, latent=2 + zdim)
        self.ode = DegradationODE(zdim)
        self.dec = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, n_sensors))
    def forward(self, x, tau, horizon_steps=TRAIN_STEPS, dt=DT_FUT, n_samples=1, sample=True, load=1.0, eps=None):
        B, Kn, _ = x.shape
        mu, logvar = self.enc(torch.cat([x, dt_feature(tau)], dim=-1))
        if sample:
            # eps — фиксированный набор случайных чисел (одинаковый для всех прогнозов): без него
            # каждый пересчёт давал бы немного другой ответ даже на тех же данных
            noise = torch.randn(n_samples, *mu.shape, device=x.device) if eps is None else eps.unsqueeze(1).expand(-1, B, -1)
            u = mu.unsqueeze(0) + noise * torch.exp(0.5 * logvar).unsqueeze(0)
        else:
            u = mu.unsqueeze(0)
        S = u.shape[0]; u = u.reshape(S * B, -1)
        D_now = torch.sigmoid(u[:, 0]); logC = LOGC0 + u[:, 1]; z = u[:, 2:]
        back = rk4_path(lambda D: self.ode(D, logC, z), D_now, PAST_STEPS, -PAST_DT)
        D_obs = interp(back, (tau[:, -1:] - tau).repeat(S, 1) / PAST_DT)
        fut = rk4_path(lambda D: self.ode(D, logC, z, load), D_now, horizon_steps, dt)
        rul = dt * torch.sigmoid((1.0 - fut[:, 1:]) / TAU).sum(dim=1)
        return {'rul': rul.view(S, B), 'obs': D_obs.view(S, B, Kn)}

# Модель: переменная окружения → рядом с app.py (Space) → папка models/ репозитория
MODEL_PATH = os.environ.get('ODEON_MODEL_PATH') or next(
    (p for p in [os.path.join(HERE, 'v4_physics.pt'), os.path.join(HERE, '..', 'models', 'v4_physics.pt')] if os.path.exists(p)),
    os.path.join(HERE, 'v4_physics.pt'))
assert os.path.exists(MODEL_PATH), f'Не найден файл модели v4_physics.pt (искали: {MODEL_PATH} и ../models/)'
phys = PhysicsRUL(len(SENSORS)).to(device)
phys.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False)['state'])
phys.eval()
K_CAL = 4.0   # калибровка 90%-интервала из ноутбука v5
print(f'Модель загружена, m = {phys.ode.m.item():.2f}; датчики: {SENSORS}')

# ---------------------------------------------------------------- логика парка
N_SAMPLES = 100
HORIZON_STEPS = 150          # 150 × 2 = 300 циклов вперёд
FLEET_SIZE = 12
P_MEAS = 0.4                 # вероятность, что за шаг от двигателя придёт замер
EPS = torch.randn(N_SAMPLES, 2 + ZDIM, generator=torch.Generator().manual_seed(2024))
WEAR_SMOOTH = 0.5            # сглаживание износа между замерами

def make_obs(X, c):
    t_now = c[-1]
    m = c >= t_now - L_MAX
    X, c = X[m][-K:], c[m][-K:]
    tau = (c - c[0]).astype(np.float32)
    if len(c) < K:
        pad = K - len(c)
        X = np.vstack([np.repeat(X[:1], pad, axis=0), X])
        tau = np.concatenate([np.zeros(pad, dtype=np.float32), tau])
    return X.astype(np.float32), tau

@torch.no_grad()
def predict_batch(items, chunk=48):
    out = []
    for i in range(0, len(items), chunk):
        obs = [make_obs(X, c) for X, c in items[i:i + chunk]]
        xb = torch.from_numpy(np.stack([o[0] for o in obs])).to(device)
        tb = torch.from_numpy(np.stack([o[1] for o in obs])).to(device)
        r = phys(xb, tb, horizon_steps=HORIZON_STEPS, n_samples=N_SAMPLES, sample=True, eps=EPS)
        ruls = r['rul'].cpu().numpy(); D = r['obs'][:, :, -1].cpu().numpy()
        med = np.median(ruls, axis=0); q05, q95 = np.percentile(ruls, [5, 95], axis=0)
        lo = np.maximum(0, med - K_CAL * (med - q05)); hi = med + K_CAL * (q95 - med)
        wear = np.clip(np.median(D, axis=0) * 100, 0, 100)
        for j in range(len(obs)):
            out.append({'med': float(med[j]), 'lo': float(lo[j]), 'hi': float(hi[j]), 'wear_raw': float(wear[j])})
    return out


class Engine:
    def __init__(self, key, name, life=None, full=None):
        self.key, self.name = key, name
        self.life = life            # фактический момент отказа (известен только для данных NASA)
        self.full = full            # полная запись NASA — из неё «приходят» новые замеры
        self.cycles, self.X, self.preds = [], [], []
        self.failed_at = None
        self.first_red = None

    @property
    def n_obs(self):
        return len(self.cycles)

    def add(self, cycle, x):
        self.cycles.append(int(cycle)); self.X.append(np.asarray(x, dtype=np.float32))

    def window(self, upto=None):
        c = np.array(self.cycles); X = np.stack(self.X)
        if upto is not None:
            m = c <= upto; c, X = c[m], X[m]
        return X, c


class Fleet:
    """Состояние парка одного посетителя: у каждого, кто открыл ссылку, — свой парк."""
    def __init__(self):
        self.engines, self.events, self.name2key = {}, [], {}
        self.meas, self.step_no = 0, 0
        self.rng = np.random.default_rng(7)

    def log(self, text, kind='info'):
        self.events.insert(0, (self.step_no, kind, text))
        del self.events[10:]


STATUS_LABEL = {'red': 'Срочно на ТО', 'amber': 'Запланировать ТО', 'green': 'Норма', 'none': 'Мало данных', 'fail': 'Отказ'}
STATUS_ORDER = {'red': 0, 'amber': 0, 'green': 0, 'none': 1, 'fail': 2}

def status_of(e, p):
    if e.failed_at is not None: return 'fail'
    if p is None or p['n'] < 5: return 'none'
    if p['lo'] < 20: return 'red'
    if p['lo'] < 60: return 'amber'
    return 'green'

def add_pred(e, r, cycle):
    r = dict(r, cycle=int(cycle), n=int(np.sum(np.array(e.cycles) <= cycle)))
    # Износ физически не уменьшается: показываем сглаженную неубывающую оценку,
    # иначе шум датчиков заставлял бы его «скакать» вверх-вниз между замерами
    prev = e.preds[-1]['wear'] if e.preds else None
    r['wear'] = r['wear_raw'] if prev is None else max(prev, prev + WEAR_SMOOTH * (r['wear_raw'] - prev))
    e.preds.append(r)
    # начало ТЕКУЩЕГО непрерывного красного периода; при выходе из красного отсчёт сбрасывается
    if status_of(e, r) == 'red':
        if e.first_red is None:
            e.first_red = int(cycle)
    else:
        e.first_red = None
    return r

def cycles_word(n):
    n = abs(int(round(n)))
    if n % 10 == 1 and n % 100 != 11: return 'цикл'
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14: return 'цикла'
    return 'циклов'

def fmt_rul(p):
    return f'> {RUL_CAP}' if p['med'] >= RUL_CAP else f"{p['med']:.0f}"

def fmt_int(p):
    return f"от {min(p['lo'], RUL_CAP):.0f}" if p['med'] >= RUL_CAP else f"{p['lo']:.0f}–{min(p['hi'], 300):.0f}"

def build_base_fleet():
    fl = Fleet()
    rng = np.random.default_rng(11)
    pending = []
    for u in list(val_arrays)[:FLEET_SIZE]:
        a = val_arrays[u]; T = len(a)
        start = int(T * rng.uniform(0.35, 0.7))
        e = Engine(f'nasa-{u}', f'Двигатель №{u:03d}', life=T, full=a)
        c = 1
        while c <= start:                      # история до начала мониторинга, замеры через 1–3 цикла
            e.add(c, a[c - 1]); c += int(rng.integers(1, 4))
        cs = [x for x in e.cycles if x >= 20 and x >= e.cycles[-1] - 60]
        checkpoints = cs[::max(1, len(cs) // 8)]
        if checkpoints[-1] != e.cycles[-1]:
            checkpoints.append(e.cycles[-1])
        pending += [(e, cp) for cp in checkpoints]
        fl.engines[e.key] = e
        fl.meas += e.n_obs
    for (e, cp), r in zip(pending, predict_batch([e.window(upto=cp) for e, cp in pending])):
        add_pred(e, r, cp)
    fl.log(f'Мониторинг запущен: {len(fl.engines)} двигателей, {fl.meas} замеров в истории.')
    return fl

def step(fl, n_steps=1):
    rng = fl.rng
    for _ in range(n_steps):
        fl.step_no += 1
        updated = []
        for e in fl.engines.values():
            if e.life is None or e.failed_at is not None or rng.random() > P_MEAS:
                continue
            gap = int(rng.integers(1, 6)) if rng.random() < 0.9 else int(rng.integers(10, 26))   # иногда длинный перерыв
            nxt = e.cycles[-1] + gap
            if nxt > e.life:
                e.failed_at = e.life
                warn = e.life - e.first_red if e.first_red is not None else None
                fl.log(f'<b>{e.name}</b>: отказ на цикле {e.life}. ' +
                       (f'Статус «Срочно на ТО» держался последние <b>{warn} {cycles_word(warn)}</b> до отказа.' if warn is not None
                        else 'Статуса «Срочно на ТО» до отказа не было.'), 'fail')
                continue
            e.add(nxt, e.full[nxt - 1]); fl.meas += 1
            updated.append(e)
        if updated:
            for e, r in zip(updated, predict_batch([e.window() for e in updated])):
                p = add_pred(e, r, e.cycles[-1])
                st = status_of(e, p)
                fl.log(f'{e.name}: замер на цикле {e.cycles[-1]}, отказ через {fmt_rul(p)} {cycles_word(min(p["med"], RUL_CAP))} — {STATUS_LABEL[st]}', st)

BASE_FLEET = build_base_fleet()      # считаем один раз при старте; каждый посетитель получает свою копию
print('Базовый парк готов:', len(BASE_FLEET.engines), 'двигателей')

def new_fleet():
    return copy.deepcopy(BASE_FLEET)

# ---------------------------------------------------------------- каталог, панель и графики
COL = {'red': '#c53030', 'amber': '#d69e2e', 'green': '#2f855a', 'none': '#a0aec0', 'fail': '#4a5568'}

def sorted_engines(fl):
    def key(e):
        p = e.preds[-1] if e.preds else None
        st = status_of(e, p)
        return (STATUS_ORDER[st], p['lo'] if (p is not None and st != 'fail') else 0.0)
    return sorted(fl.engines.values(), key=key)

def forecast_change(e):
    if len(e.preds) < 2:
        return '<span class="muted">—</span>'
    a, b = e.preds[-2], e.preds[-1]
    d = (b['cycle'] + min(b['med'], RUL_CAP)) - (a['cycle'] + min(a['med'], RUL_CAP))
    if abs(d) < 1:
        return '<span class="muted">без изменений</span>'
    if d < 0:
        return f'<span class="earlier">раньше на {abs(d):.0f}</span>'
    return f'<span class="later">позже на {d:.0f}</span>'

def catalog_html(fl):
    rows = []
    for e in sorted_engines(fl):
        p = e.preds[-1] if e.preds else None
        st = status_of(e, p)
        if st == 'fail':
            warn = e.failed_at - e.first_red if e.first_red is not None else None
            note = (f'отказ на цикле {e.failed_at}; «срочно» за {warn} {cycles_word(warn)} до отказа' if warn is not None
                    else f'отказ на цикле {e.failed_at}')
            cells = ['—', '—', '—', f'<span class="muted">{note}</span>']
        elif p is None:
            cells = ['—', '—', '—', '<span class="muted">—</span>']
        else:
            cells = [f"{p['wear']:.0f}", f'<b>{fmt_rul(p)}</b>', fmt_int(p), forecast_change(e)]
        rows.append(
            f'<tr class="st-{st}"><td class="name">{e.name}</td>'
            f'<td><span class="badge b-{st}">{STATUS_LABEL[st]}</span></td>'
            f'<td class="num">{cells[0]}</td><td class="num">{cells[1]}</td><td class="num">{cells[2]}</td>'
            f'<td class="num">{e.cycles[-1] if e.cycles else "—"}</td><td class="num">{e.n_obs}</td><td>{cells[3]}</td></tr>')
    head = ('<tr><th>Двигатель</th><th>Статус</th><th class="num">Износ, %</th><th class="num">Отказ через, циклов</th>'
            '<th class="num">90%-интервал</th><th class="num">Последний замер</th><th class="num">Замеров</th>'
            '<th>Изменение прогноза</th></tr>')
    return (f'<div class="panel"><div class="panel-title">Каталог двигателей <span class="muted">— самые срочные сверху</span></div>'
            f'<div class="table-wrap"><table class="catalog">{head}{"".join(rows)}</table></div></div>')

def sidebar_html(fl):
    items = []
    for e in sorted_engines(fl):
        p = e.preds[-1] if e.preds else None
        st = status_of(e, p)
        val = 'отказ' if st == 'fail' else ('—' if p is None else fmt_rul(p))
        short = e.name.replace('Двигатель ', '')
        items.append(f'<div class="side-row"><span class="side-name">{short}</span><span class="pill p-{st}">{val}</span></div>')
    return (f'<div class="panel side"><div class="panel-title">Остаток ресурса</div>'
            f'<div class="side-sub muted">циклов до прогнозируемого отказа</div>{"".join(items)}</div>')

def summary_html(fl):
    sts = [status_of(e, e.preds[-1] if e.preds else None) for e in fl.engines.values()]
    parts = [f'<span class="sum-item"><span class="sum-label">Двигателей</span> <b>{len(fl.engines)}</b></span>']
    for st in ['red', 'amber', 'green', 'none', 'fail']:
        parts.append(f'<span class="sum-item"><span class="dot" style="background:{COL[st]}"></span>'
                     f'<span class="sum-label">{STATUS_LABEL[st]}</span> <b>{sts.count(st)}</b></span>')
    parts.append(f'<span class="sum-item"><span class="sum-label">Получено замеров</span> <b>{fl.meas}</b></span>')
    parts.append(f'<span class="sum-item"><span class="sum-label">Шаг симуляции</span> <b>{fl.step_no}</b></span>')
    return '<div class="summary">' + ''.join(parts) + '</div>'

def log_html(fl):
    rows = ''.join(f'<div class="log-row"><span class="log-step">шаг {s}</span><span class="dot" style="background:{COL.get(k, "#718096")}"></span>'
                   f'<span>{t}</span></div>' for s, k, t in fl.events)
    return f'<div class="panel"><div class="panel-title">Последние события</div>{rows}</div>'

def detail_figure(fl, name, show_fact):
    fig = Figure(figsize=(11, 6.8))
    ax, ax2 = fig.subplots(2, 1, sharex=True, gridspec_kw={'height_ratios': [1.7, 1]})
    e = fl.engines.get(fl.name2key.get(name)) if (fl is not None and name) else None
    if e is None or not e.preds:
        ax.text(0.5, 0.5, 'Нет данных для этого двигателя', ha='center', va='center', transform=ax.transAxes)
        ax.set_axis_off(); ax2.set_axis_off()
        return fig
    P = e.preds
    pc = np.array([p['cycle'] for p in P]); med = np.array([p['med'] for p in P])
    lo = np.array([p['lo'] for p in P]); hi = np.array([p['hi'] for p in P])
    capped = med >= RUL_CAP
    fail = pc + np.minimum(med, RUL_CAP)
    now = e.failed_at if e.failed_at else e.cycles[-1]
    blue = '#2b6cb0'

    # Верхний график: по горизонтали — цикл работы двигателя. Каждая строка — прогноз, сделанный
    # на очередном замере (по вертикали — когда он сделан): точка — ожидаемый цикл отказа, отрезок — 90%-интервал.
    ax.hlines(pc, pc + lo, pc + np.minimum(hi, 300), color=blue, alpha=0.25, lw=4 if len(pc) <= 25 else 2.5, label='90%-интервал момента отказа')
    ax.plot(fail, pc, '-', color=blue, lw=1, alpha=0.6)
    if (~capped).any():
        ax.plot(fail[~capped], pc[~capped], 'o', color=blue, ms=5, label='ожидаемый цикл отказа')
    if capped.any():
        ax.plot(fail[capped], pc[capped], '>', mfc='white', color=blue, ms=6,
                label=f'ресурс больше {RUL_CAP} циклов (точнее пока не определить)')
    lim = np.array([pc.min() - 10, max((pc + np.minimum(hi, 300)).max(), (e.life or 0) if show_fact else 0) + 10])
    ax.plot(lim, lim, ':', color='#718096', lw=1, label='момент прогноза (отказ не может быть левее)')
    if show_fact and e.life:
        ax.axvline(e.life, color='#c53030', ls='--', lw=2, label=f'фактический отказ (цикл {e.life})')
    ax.axvline(now, color='#4a5568', lw=1, alpha=0.6)
    last = (f'Последний прогноз (цикл {pc[-1]}): отказ около цикла {fail[-1]:.0f}' +
            (f', ресурс больше {RUL_CAP} циклов' if capped[-1] else f', интервал {pc[-1] + lo[-1]:.0f}–{pc[-1] + min(hi[-1], 300):.0f}'))
    ax.text(0.01, 0.97, last, transform=ax.transAxes, va='top', fontsize=9, color='#2d3748',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#cbd5e0'))
    ax.set_ylim(pc.min() - 6, pc.max() + 6)
    ax.set_ylabel('когда сделан прогноз, цикл'); ax.grid(alpha=0.25)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.88), fontsize=8, framealpha=0.95)
    ax.set_title(f'{e.name} — {STATUS_LABEL[status_of(e, P[-1])]}. Прогноз момента отказа после каждого замера', fontsize=11, loc='left')

    # Нижний график: износ по той же оси времени и моменты замеров (видны пропуски)
    ax2.plot(pc, [p['wear'] for p in P], 'o-', color='#c05621', ms=4, label='износ')
    cyc = np.array(e.cycles); m = cyc >= pc[0] - 30
    ax2.plot(cyc[m], np.full(m.sum(), 4.0), '|', color='#718096', ms=12, label='замеры')
    ax2.axvline(now, color='#4a5568', lw=1, alpha=0.6, label='сейчас' if not e.failed_at else 'момент отказа')
    if show_fact and e.life:
        ax2.axvline(e.life, color='#c53030', ls='--', lw=2)
    ax2.set_ylim(0, 105); ax2.set_ylabel('износ, %'); ax2.set_xlabel('цикл работы двигателя')
    ax2.legend(loc='upper left', fontsize=8, framealpha=0.9); ax2.grid(alpha=0.25)
    ax.set_xlim(*lim)
    for a in (ax, ax2):
        for s in ('top', 'right'):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    return fig

# ---------------------------------------------------------------- загрузка своих замеров
def read_measurements(path):
    df = pd.read_csv(path, sep=None, engine='python')
    if 'unit' not in df.columns:            # формат NASA: без заголовка, через пробелы
        df = pd.read_csv(path, sep=r'\s+', header=None, names=COLS)
    return df

MAX_UPLOAD_ROWS = 20000
MAX_UPLOAD_UNITS = 10        # бесплатный CPU: не больше 10 двигателей за одну загрузку
PREDS_PER_UPLOAD = 20

def ingest_csv(fl, path):
    if not path:
        return 'Файл не выбран.'
    try:
        df = read_measurements(path)
    except Exception as ex:
        return f'Не удалось прочитать файл: {html.escape(str(ex))}'
    missing = [c for c in ['unit', 'cycle'] + SENSORS if c not in df.columns]
    if missing:
        return 'В файле не хватает столбцов: ' + ', '.join(missing)
    if len(df) > MAX_UPLOAD_ROWS:
        return f'Файл слишком большой для прототипа: {len(df)} строк (максимум {MAX_UPLOAD_ROWS}).'
    try:
        df = df.dropna(subset=['unit', 'cycle'] + SENSORS)
        df['cycle'] = df['cycle'].astype(int)
    except Exception as ex:
        return f'Не удалось разобрать номера циклов: {html.escape(str(ex))}'
    n_units = df.unit.nunique()
    if n_units > MAX_UPLOAD_UNITS:
        keep = sorted(df.unit.unique())[:MAX_UPLOAD_UNITS]
        df = df[df.unit.isin(keep)]
    added, pending = 0, []
    for u, g in df.sort_values(['unit', 'cycle']).groupby('unit'):
        key = f'up-{u}'
        if key not in fl.engines:
            fl.engines[key] = Engine(key, f'Загруженный {html.escape(str(u))}')
        e = fl.engines[key]
        last = e.cycles[-1] if e.cycles else 0
        g = g[g.cycle > last].drop_duplicates('cycle')
        for c, x in zip(g.cycle.values, normalize_values(g[SENSORS].values)):
            e.add(int(c), x); added += 1
        pending += [(e, int(c)) for c in g.cycle.values[-PREDS_PER_UPLOAD:]]   # прогноз на последних новых замерах
    fl.meas += added
    if pending:
        for (e, c), r in zip(pending, predict_batch([e.window(upto=c) for e, c in pending])):
            add_pred(e, r, c)
    fl.log(f'Загружен файл: {added} замеров, двигателей: {df.unit.nunique()}')
    note = (f' В файле {n_units} двигателей — для прототипа взяты первые {MAX_UPLOAD_UNITS}.' if n_units > MAX_UPLOAD_UNITS else '')
    if added == 0:
        return 'Новых замеров нет: все циклы из файла уже есть в каталоге.' + note
    return f'Загружено замеров: **{added}**, двигателей: **{df.unit.nunique()}**. Они появились в каталоге.' + note

# Пример файла: два тестовых двигателя NASA с обрезанной историей, под номерами 901 и 902
example = test_df[test_df.unit.isin([3, 15])][['unit', 'cycle'] + SENSORS].copy()
example['unit'] = example['unit'].map({3: 901, 15: 902})
EXAMPLE_PATH = os.path.join(HERE, 'example_measurements.csv')
example.to_csv(EXAMPLE_PATH, index=False)

# ---------------------------------------------------------------- интерфейс
CSS = """
.gradio-container {max-width: 1500px !important; margin: 0 auto;}
.app-head h1 {font-size: 26px; font-weight: 700; margin: 4px 0 2px; letter-spacing: -0.01em;}
.app-head p {margin: 0; color: var(--body-text-color-subdued); font-size: 14px;}
.muted {color: var(--body-text-color-subdued);}
.panel {border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 12px 14px; background: var(--background-fill-primary);}
.panel-title {font-weight: 600; font-size: 15px; margin-bottom: 8px;}
.summary {display: flex; flex-wrap: wrap; gap: 6px 22px; font-size: 14px; padding: 4px 2px;}
.sum-item {display: inline-flex; align-items: center; gap: 6px;}
.sum-label {color: var(--body-text-color-subdued);}
.dot {display: inline-block; width: 9px; height: 9px; border-radius: 2px; flex: none;}
.table-wrap {overflow-x: auto;}
table.catalog {width: 100%; border-collapse: collapse; font-size: 14px;}
table.catalog th {text-align: left; font-weight: 600; font-size: 12px; color: var(--body-text-color-subdued);
  padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary); white-space: nowrap;}
table.catalog td {padding: 7px 10px; border-bottom: 1px solid var(--border-color-primary); white-space: nowrap;}
table.catalog .num {text-align: right; font-variant-numeric: tabular-nums;}
table.catalog td.name {font-weight: 600; border-left: 4px solid transparent;}
tr.st-red td.name {border-left-color: #c53030;} tr.st-amber td.name {border-left-color: #d69e2e;}
tr.st-green td.name {border-left-color: #2f855a;} tr.st-none td.name {border-left-color: #a0aec0;}
tr.st-fail td.name {border-left-color: #4a5568;} tr.st-fail td {opacity: 0.75;}
.badge {display: inline-block; padding: 2px 9px; border-radius: 4px; font-size: 12px; font-weight: 600;}
.b-red {background: rgba(197,48,48,.12); color: #c53030;} .b-amber {background: rgba(214,158,46,.16); color: #b7791f;}
.b-green {background: rgba(47,133,90,.12); color: #2f855a;} .b-none {background: rgba(160,174,192,.18); color: #718096;}
.b-fail {background: rgba(74,85,104,.15); color: #4a5568;}
.earlier {color: #c53030;} .later {color: #2f855a;}
.side .side-sub {font-size: 12px; margin: -6px 0 8px;}
.side-row {display: flex; justify-content: space-between; align-items: center; padding: 4px 0;
  border-bottom: 1px solid var(--border-color-primary); font-size: 13px;}
.side-row:last-child {border-bottom: none;}
.pill {min-width: 50px; text-align: center; padding: 2px 6px; border-radius: 4px; color: #fff; font-weight: 600;
  font-size: 12px; font-variant-numeric: tabular-nums;}
.p-red {background: #c53030;} .p-amber {background: #d69e2e;} .p-green {background: #2f855a;}
.p-none {background: #a0aec0;} .p-fail {background: #4a5568;}
.log-row {display: flex; align-items: center; gap: 8px; font-size: 13px; padding: 3px 0;}
.log-step {color: var(--body-text-color-subdued); min-width: 52px; font-variant-numeric: tabular-nums;}
"""

THEME = gr.themes.Default(primary_hue='slate', neutral_hue='slate',
                          font=[gr.themes.GoogleFont('Inter'), 'Arial', 'sans-serif'])
GRADIO6 = int(gr.__version__.split('.')[0]) >= 6
STYLE = {} if GRADIO6 else {'theme': THEME, 'css': CSS}       # в Gradio 6 тема и стили передаются в launch()

def render_all(fl, selected=None, show_fact=False):
    if fl is None:
        fl = new_fleet()
    names = [e.name for e in sorted_engines(fl)]
    fl.name2key = {e.name: k for k, e in fl.engines.items()}
    if selected not in fl.name2key:
        selected = names[0] if names else None
    return (fl, summary_html(fl), catalog_html(fl), sidebar_html(fl), gr.Dropdown(choices=names, value=selected),
            detail_figure(fl, selected, show_fact), log_html(fl))

def run_steps(fl, n, selected, show_fact):
    if fl is None:
        fl = new_fleet()
    step(fl, n)
    return render_all(fl, selected, show_fact)

def on_step(fl, s, f):
    """Поступил новый шаг замеров: часть двигателей присылает по замеру, прогнозы пересчитываются."""
    return run_steps(fl, 1, s, f)

def on_ff(fl, s, f):
    """Промотать 10 шагов симуляции."""
    return run_steps(fl, 10, s, f)

def on_reset(fl, s, f):
    """Начать мониторинг заново."""
    return render_all(new_fleet(), None, f)

def on_detail(fl, s, f):
    """Подробный график по выбранному двигателю."""
    return detail_figure(fl, s, f)

def on_upload(fl, path, s, f):
    """Загрузка своего CSV с замерами."""
    if fl is None:
        fl = new_fleet()
    msg = ingest_csv(fl, path)
    return (*render_all(fl, s, f), msg)

with gr.Blocks(title='ODEon — мониторинг парка двигателей', **STYLE) as app:
    fleet_state = gr.State(None, time_to_live=3 * 3600)
    gr.HTML('<div class="app-head"><h1>ODEon — прогноз отказов парка двигателей</h1>'
            '<p>Замеры датчиков поступают нерегулярно. После каждого замера нейросеть с физическим законом износа '
            'пересчитывает, когда двигатель выйдет из строя, и с каким интервалом. '
            'Поток замеров — реальные записи NASA C-MAPSS по двигателям, которых модель не видела при обучении.</p></div>')
    with gr.Row(equal_height=True):
        step_btn = gr.Button('Поступили новые замеры', variant='primary')
        ff_btn = gr.Button('Промотать 10 шагов')
        reset_btn = gr.Button('Начать заново')
        live = gr.Checkbox(label='Живой режим: замеры каждые 1,5 с', value=False)
    summary = gr.HTML()
    with gr.Row():
        with gr.Column(scale=5):
            catalog = gr.HTML()
        with gr.Column(scale=1, min_width=210):
            sidebar = gr.HTML()
    with gr.Row(equal_height=True):
        engine_dd = gr.Dropdown(choices=[], label='Двигатель для подробного графика', scale=2)
        show_fact = gr.Checkbox(label='Показать фактический отказ (проверка на данных NASA)', value=False, scale=1)
    detail_plot = gr.Plot(show_label=False)
    log_box = gr.HTML()
    with gr.Accordion('Загрузить свои замеры (CSV)', open=False):
        gr.Markdown('Файл со столбцами `unit` (номер двигателя), `cycle` (цикл работы) и показаниями датчиков: '
                    + ', '.join(f'`{s}`' for s in SENSORS) + '. Подходит и исходный файл NASA C-MAPSS (txt без заголовка). '
                    'Пример формата — справа.')
        with gr.Row():
            upload = gr.File(label='Файл с замерами', file_types=['.csv', '.txt'], type='filepath')
            gr.File(value=EXAMPLE_PATH, label='Пример файла', interactive=False)
        upload_msg = gr.Markdown()
    with gr.Accordion('Как читать экран', open=False):
        gr.Markdown(
            '- **Статус** определяется по нижней границе 90%-интервала: «Срочно на ТО» — меньше 20 циклов, '
            '«Запланировать ТО» — меньше 60, «Норма» — больше. «Мало данных» — пока меньше пяти замеров.\n'
            '- **Остаток ресурса** (панель справа) — сколько циклов осталось до прогнозируемого отказа.\n'
            '- **Подробный график**: по горизонтали — цикл работы двигателя. Каждая строка — прогноз, сделанный на очередном замере: '
            'точка — ожидаемый цикл отказа, полоса — 90%-интервал. С новыми замерами прогнозы сходятся к одной вертикали — '
            'к моменту отказа; галочка «Показать фактический отказ» рисует реальный момент поломки красной линией.\n'
            '- **Износ** физически не уменьшается, поэтому показывается сглаженная неубывающая оценка.\n'
            '- «> 125» означает, что ресурс большой: так модель обучалась, точнее для «здоровых» двигателей она не определяет.\n\n'
            'Прототип: поток замеров имитируется на реальных записях NASA C-MAPSS (FD001).')
    timer = gr.Timer(1.5, active=False)

    ins = [fleet_state, engine_dd, show_fact]
    outs = [fleet_state, summary, catalog, sidebar, engine_dd, detail_plot, log_box]
    step_btn.click(on_step, ins, outs)
    ff_btn.click(on_ff, ins, outs)
    reset_btn.click(on_reset, ins, outs)
    timer.tick(on_step, ins, outs, show_progress='hidden')
    live.change(lambda v: gr.Timer(active=v), live, timer)
    engine_dd.change(on_detail, ins, detail_plot, show_progress='hidden')
    show_fact.change(on_detail, ins, detail_plot)
    upload.upload(on_upload, [fleet_state, upload, engine_dd, show_fact], outs + [upload_msg])
    app.load(render_all, ins, outs)

app.queue(default_concurrency_limit=4)

if __name__ == '__main__':
    launch_kw = {'ssr_mode': False}
    if GRADIO6:
        launch_kw.update(theme=THEME, css=CSS)
    if 'google.colab' in sys.modules:          # в Colab — публичная ссылка gradio.live
        launch_kw.update(share=True)
    elif 'SPACE_ID' not in os.environ:         # на своём компьютере — сразу открыть браузер
        launch_kw.update(inbrowser=True)
        print('Приложение откроется в браузере (обычно http://127.0.0.1:7860; точный адрес — в строке «Running on local URL»). Остановить — Ctrl+C или закрыть это окно.')
    app.launch(**launch_kw)
