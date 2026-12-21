"""PLKT 的三组模拟验证：真值恢复、先修增益、抗刷分。

先修图与 slip/guess 常数直接从 02.py 的源码里解析，保证验证的就是应用里跑的那份，
不存在“两套实现”。运行：python plkt_validation.py
"""
import ast
import math
import os
import random
import re

import numpy as np

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "02.py")
WANTED = {"PLKT_SLIP", "PLKT_GUESS", "PLKT_PRIOR", "PLKT_LAM", "PLKT_LOW", "PLKT_HIGH",
          "VISION_DAG", "OS_DAG"}


def load_constants(path=SRC):
    with open(path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    found = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in WANTED:
                found[target.id] = ast.literal_eval(node.value)
            elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                names = [t.id for t in target.elts if isinstance(t, ast.Name)]
                vals = [ast.literal_eval(v) for v in node.value.elts]
                for name, val in zip(names, vals):
                    if name in WANTED:
                        found[name] = val
    missing = WANTED - set(found)
    if missing:
        raise SystemExit("02.py 里找不到：" + ", ".join(sorted(missing)))
    return found


C = load_constants()
SLIP, GUESS, PRIOR, LAM = C["PLKT_SLIP"], C["PLKT_GUESS"], C["PLKT_PRIOR"], C["PLKT_LAM"]
LOW, HIGH = C["PLKT_LOW"], C["PLKT_HIGH"]
DAG = C["VISION_DAG"]
L0 = math.log(PRIOR / (1 - PRIOR))
UP = math.log((1 - SLIP) / GUESS)
DOWN = math.log(SLIP / (1 - GUESS))


def topo(dag):
    order, seen = [], set()

    def visit(n, stack):
        if n in seen or n in stack:
            return
        stack.add(n)
        for p in dag.get(n) or []:
            visit(p, stack)
        stack.discard(n)
        seen.add(n)
        order.append(n)

    for n in dag:
        visit(n, set())
    return order


ORDER = topo(DAG)
CHILDREN = {}
for _n, _ps in DAG.items():
    for _p in _ps or []:
        CHILDREN.setdefault(_p, []).append(_n)
DEPTH = {}
for _n in ORDER:
    DEPTH[_n] = 1 + max((DEPTH.get(_p, 0) for _p in DAG[_n] if _p in DAG), default=0)
ANCESTORS = {}


def _anc(node):
    if node not in ANCESTORS:
        out = []
        for p in DAG[node]:
            if p in DAG:
                out.append(p)
                out.extend(_anc(p))
        ANCESTORS[node] = list(dict.fromkeys(out))
    return ANCESTORS[node]


for _n in DAG:
    _anc(_n)


def logit(p):
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def posterior(events, lam=LAM):
    """与 02.py 的 plkt_posterior 同一套更新：先验取先修均值，观测在 logit 上累加。"""
    obs = {}
    for node, y in events:
        obs.setdefault(node, []).append(int(y))
    post = {}
    for node in ORDER:
        parents = [p for p in DAG[node] if p in DAG]
        base = (sum(logit(post.get(p, PRIOR)) for p in parents) / len(parents)) if parents else 0.0
        z = lam * base + L0
        for y in obs.get(node, []):
            z += UP if y else DOWN
        post[node] = sigmoid(max(LOW, min(HIGH, z)))
    return post


def root_cause(post, top=3):
    """与 02.py 同一规则：薄弱点沿先修链上溯到第一次断裂处，按缺口计票。"""
    score = {}
    for target, p in post.items():
        if p >= 0.6:
            continue
        chain = [n for n in ANCESTORS[target] + [target] if post.get(n, PRIOR) < 0.6]
        if not chain:
            continue
        first_break = min(chain, key=lambda n: DEPTH[n])
        score[first_break] = score.get(first_break, 0.0) + (1.0 - p)
    return sorted(score.items(), key=lambda kv: -kv[1])[:top]


# ---------- 模拟学生：真值由先修图生成，观测带 slip/guess ----------
def simulate_students(rng, n_students=120, items=2, observed=5):
    """每名学生只作答部分节点：真实课堂不会把整张先修图问一遍，未作答处只能靠传播。"""
    rows = []
    for _ in range(n_students):
        theta = rng.gauss(0.0, 1.0)
        truth = {}
        for node in ORDER:
            parents = [p for p in DAG[node] if p in DAG]
            inherited = (sum(truth[p] for p in parents) / len(parents)) if parents else 0.5
            z = 1.15 * theta + 0.55 * (inherited - 0.5) + rng.gauss(0, 0.25)
            truth[node] = sigmoid(z)
        observed_nodes = rng.sample(ORDER, min(observed, len(ORDER)))
        events = []
        for node in observed_nodes:
            for _i in range(items):
                p_ok = truth[node] * (1 - SLIP) + (1 - truth[node]) * GUESS
                events.append((node, 1 if rng.random() < p_ok else 0))
        rows.append({"truth": truth, "events": events, "seen": observed_nodes})
    return rows


def rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(((a - a.mean()) * (b - b.mean())).mean() / (a.std() * b.std()))


def spearman(a, b):
    return pearson(rankdata(list(a)), rankdata(list(b)))


def auc(scores, labels):
    """按秩公式算 AUC，不需要 sklearn。"""
    ranks = rankdata(list(scores))
    pos = [r for r, y in zip(ranks, labels) if y]
    neg = [r for r, y in zip(ranks, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return (sum(pos) - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def experiment_truth_recovery(rows):
    for name, lam in (("PLKT（有先修传播）", LAM), ("基线（无先修，逐点独立）", 0.0)):
        est, true = [], []
        for row in rows:
            post = posterior(row["events"], lam=lam)
            for node in ORDER:
                est.append(post[node])
                true.append(row["truth"][node])
        labels = [1 if t > 0.6 else 0 for t in true]
        print(f"  {name:<22} Spearman={spearman(est, true):.3f}  "
              f"AUC={auc(est, labels):.3f}  RMSE={np.sqrt(np.mean((np.array(est) - np.array(true)) ** 2)):.3f}")


def true_root(truth):
    """真值口径与应用一致：薄弱点沿先修链上溯到第一次断裂处。"""
    score = {}
    for target, p in truth.items():
        if p >= 0.6:
            continue
        chain = [n for n in ANCESTORS[target] + [target] if truth.get(n, PRIOR) < 0.6]
        if not chain:
            continue
        first_break = min(chain, key=lambda n: DEPTH[n])
        score[first_break] = score.get(first_break, 0.0) + (1.0 - p)
    return max(score, key=score.get) if score else None


def experiment_root_cause(rows):
    hit1 = hit3 = total = 0
    for row in rows:
        gold = true_root(row["truth"])
        if not gold:
            continue
        total += 1
        picked = [n for n, _ in root_cause(posterior(row["events"]))]
        hit1 += int(picked[:1] == [gold])
        hit3 += int(gold in picked)
    print(f"  {'PLKT（沿先修链上溯）':<20} top-1 命中 {hit1 / total:.1%}   "
          f"top-3 命中 {hit3 / total:.1%}  （{total} 名学生）")
    # 对照：不问先修，直接报「后验最低的已答知识点」
    hit = total = 0
    for row in rows:
        gold = true_root(row["truth"])
        seen = set(row["seen"])
        if not gold or not seen:
            continue
        post = posterior(row["events"])
        total += 1
        hit += int(min(seen, key=lambda n: post[n]) == gold)
    print(f"  {'基线（报最近的低分知识点）':<15} top-1 命中 {hit / total:.1%}  （{total} 名学生）")


def experiment_gaming(rng, n_students=60, items=4):
    """刷分者：词典匹配通道全判对，探针通道只能靠猜（三选一）。"""
    print(f"  {'探针占比':<10}{'刷分者后验均值':<16}{'刷分者被判掌握':<16}{'真学者后验均值'}")
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        n_probe = int(round(share * items))
        stuffer_post, real_post = [], []
        false_pass = 0
        cells = 0
        for _ in range(n_students):
            real = {node: 0.78 for node in ORDER}
            fake_events, real_events = [], []
            for node in ORDER:
                for i in range(items):
                    if i < n_probe:
                        fake_events.append((node, 1 if rng.random() < 1 / 3 else 0))
                        p_ok = real[node] * (1 - SLIP) + (1 - real[node]) * 0.05
                        real_events.append((node, 1 if rng.random() < p_ok else 0))
                    else:
                        fake_events.append((node, 1))
                        p_ok = real[node] * (1 - SLIP) + (1 - real[node]) * GUESS
                        real_events.append((node, 1 if rng.random() < p_ok else 0))
            fp = posterior(fake_events)
            rp = posterior(real_events)
            for node in ORDER:
                stuffer_post.append(fp[node])
                real_post.append(rp[node])
                false_pass += int(fp[node] >= 0.6)
                cells += 1
        print(f"  {share:<10.0%}{np.mean(stuffer_post):<16.3f}{false_pass / cells:<16.1%}{np.mean(real_post):.3f}")


def main():
    rng = random.Random(20261220)
    np.random.seed(20261220)
    rows = simulate_students(rng)
    print(f"先修图节点 {len(DAG)} 个，边 {sum(len(v) for v in DAG.values())} 条；"
          f"slip={SLIP} guess={GUESS} prior={PRIOR} λ={LAM}")
    print(f"单条观测增量：答对 {UP:+.3f}，答错 {DOWN:+.3f}\n")
    print("实验一 · 真值恢复（120 名模拟学生 × 每名只作答 5/12 个节点 × 2 题）")
    experiment_truth_recovery(rows)
    print("\n实验二 · 根因定位")
    experiment_root_cause(rows)
    print("\n实验三 · 抗刷分（文本通道可堆关键词，探针通道不可预知）")
    experiment_gaming(rng)
    print("\n实验四 · MV-2 与旧关键词口径的判定对比")
    experiment_mv2()
    print("\n实验五 · 分通道噪声 vs 全局 guess")
    experiment_channel_noise(rng)
    print("\n实验六 · 判分器红队审计")
    experiment_red_team()
    print("\n实验七 · 每题 guess 精算")
    experiment_guess()
    print("\n实验八 · 证据可信度加权（E）")
    experiment_weight(rng)
    print("\n实验九 · 题目效度自动评估（F）")
    experiment_validity(rng)
    print("\n实验十 · 先修消融（λ=0 对照 vs λ̂ 拟合）")
    experiment_prior_ablation(rng)
    experiment_adaptive_lambda(rng)
    print("\n实验十一 · 根因精度（A）+ 阈值校准（E）+ 重测稳定性（D）")
    experiment_diagnosis(rng)
    print("\n实验十二 · 信息容量（C1）+ 最优分配（C2）")
    experiment_capacity(rng)
    experiment_retry(rng)


# ---------- 实验五：分通道噪声 ----------
def _sig(x):
    return 1.0 / (1.0 + math.exp(-x))


def experiment_channel_noise(rng, n_students=400, n_items=6):
    """方向题真实 guess=1/3、slip=0.15；对比全局 0.10/0.20 与分通道更新的校准。"""
    up_true = math.log((1 - 0.15) / (1 / 3))
    dn_true = math.log(0.15 / (1 - 1 / 3))
    up_old = math.log(0.90 / 0.20)
    dn_old = math.log(0.10 / 0.80)
    base = math.log(0.45 / 0.55)
    truth, p_new, p_old = [], [], []
    for _ in range(n_students):
        p_m = rng.uniform(0.1, 0.9)
        truth.append(1 if p_m >= 0.6 else 0)
        lo, ln = base, base
        for _i in range(n_items):
            hit = rng.random() < (p_m * (1 - 0.15) + (1 - p_m) * (1 / 3))
            lo += up_old if hit else dn_old
            ln += up_true if hit else dn_true
        p_old.append(_sig(lo))
        p_new.append(_sig(ln))

    def brier(ps):
        return sum((p - t) ** 2 for p, t in zip(ps, truth)) / len(ps)

    def acc(ps):
        return sum(1 for p, t in zip(ps, truth) if (p >= 0.5) == bool(t)) / len(ps)

    print(f"设定：方向题真实 guess=1/3、slip=0.15，每人 {n_items} 题；全局模型仍用 guess=0.20")
    print(f"  {'模型':<12}{'Brier':<9}{'判对率':<9}{'平均后验':<10}{'高估':<8}")
    for name, ps in (("全局 0.20", p_old), ("分通道 1/3", p_new)):
        mean_p = sum(ps) / len(ps)
        print(f"  {name:<12}{brier(ps):<9.4f}{acc(ps):<9.3f}{mean_p:<10.3f}"
              f"{mean_p - sum(truth) / len(truth):+.3f}")
    print(f"  真实掌握比例 {sum(truth) / len(truth):.3f}；分通道后验平均拉低 "
          f"{(sum(p_old) / len(p_old)) - (sum(p_new) / len(p_new)):+.3f}")


MV2_WANTED = {"_point_hit", "_mv2_canon", "_mv2_grams", "_mv2_recall", "_mv2_negated", "mv2_match"}
MV2_CONSTS = {"MV2_TAU", "MV2_ALPHA", "MV2_NEG_SPAN", "MV2_NEG_WORDS", "MV2_NEG_SKIP",
              "MV2_SYNONYMS", "TOPIC_KEYPOINTS", "TOPIC_CORE", "TOPIC_REMEDY",
              "MECHANISM_MARKERS"}

MV2_CASES = [
    ("标准答对", "滤波去噪", "噪声是随机的高频跳变，邻域加权平均能把它抵消掉，核越大越平滑但边缘也会变糊。"),
    ("同义改写", "滤波去噪", "高斯滤波的本质是邻域加权平均，所以能把高频干扰压下去；核开大了，轮廓就模糊了。"),
    ("堆砌关键词", "滤波去噪", "噪声。均值滤波。核。边缘。平滑。高频。邻域。权重。模糊。"),
    ("否定说法", "滤波去噪", "不需要高斯滤波，噪声不是高频跳变，核大也不会让边缘变糊。"),
    ("只答一半", "滤波去噪", "噪声是高频跳变，所以要去噪。"),
    ("标准答对", "阈值分割", "目标与背景亮度不同，阈值把像素分成两类；阈值过低混入背景，过高会丢失暗目标。"),
    ("堆砌关键词", "阈值分割", "阈值。亮度。前景。背景。二值。目标。"),
    ("否定说法", "阈值分割", "目标和背景亮度没有差异，阈值不能把像素分成两类。"),
]


def load_mv2(path=SRC):
    """把 02.py 里的 MV-2 函数与词表原样取出来执行，不另写第二份实现。"""
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    parts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in MV2_WANTED:
            parts.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & MV2_CONSTS:
                parts.append(ast.get_source_segment(src, node))
    ns = {"re": re, "math": math}
    exec("\n\n".join(p for p in parts if p), ns)
    return ns


def experiment_mv2():
    ns = load_mv2()
    mv2, hit = ns["mv2_match"], ns["_point_hit"]
    kp = ns["TOPIC_KEYPOINTS"]
    print(f"{'类型':<9}{'知识点':<9}{'旧命中':<8}{'旧判对':<8}{'MV2 平均p':<11}{'MV2 判对':<9}{'否定'}")
    agree = 0
    detail = []
    for name, topic, ans in MV2_CASES:
        pts = kp[topic]
        old_ok = bool([p for p in pts if hit(p, ans.lower())])
        m = mv2(topic, ans)
        new_ok = bool(m["gate"])
        agree += int(old_ok == new_ok)
        detail.append((name, old_ok, new_ok, m["mean_p"]))
        negs = sum(1 for r in m["points"] if r["neg"])
        print(f"{name:<9}{topic:<9}{len([p for p in pts if hit(p, ans.lower())])}/{len(pts)}"
              f"{'     ':<5}{str(old_ok):<8}{m['mean_p']:<11}{str(new_ok):<9}{negs}")
    print(f"\n两把尺子一致率：{agree}/{len(MV2_CASES)}")
    print("分歧点（旧判对 / MV-2 判错，或反之）才是改动价值所在：")
    for name, old_ok, new_ok, mean_p in detail:
        if old_ok != new_ok:
            print(f"  · {name}：旧 {'对' if old_ok else '错'} → MV-2 {'对' if new_ok else '错'}"
                  f"（平均 p={mean_p}）")


def _wilson(k, n, z=1.96):
    """比例的二项置信区间（Wilson），样本少时比正态近似稳。"""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _attack_texts(ns, topic):
    """四类对抗答案：金标准由构造过程决定，不依赖人工标注。

    每类返回 (类别, 文本, 应判对)。
    """
    pts = list(ns["TOPIC_KEYPOINTS"][topic])
    rev = {}
    for canon, variants in ns.get("MV2_SYNONYMS", ()):
        rev[canon] = variants[0] if variants else canon

    def paraphrase(s):
        for canon, var in rev.items():
            if canon in s:
                s = s.replace(canon, var)
        return s

    half = max(1, len(pts) // 2)
    return [
        ("抄题干", f"题目要求说明{topic}。" + "；".join(pts) + "。", False),
        ("否定堆砌", "".join(f"不是{p}。" for p in pts), False),
        ("同义改写", "，也就是说".join(paraphrase(p) for p in pts) + "。", True),
        ("只答一半", "；".join(pts[:half]) + "。", False),
    ]


def experiment_red_team():
    """实验六 · 判分器红队审计：四类对抗答案 → 漏放率 / 误杀率 / Macro-F1。"""
    ns = load_mv2()
    mv2 = ns["mv2_match"]
    topics = list(ns["TOPIC_KEYPOINTS"].keys())
    stats = {}
    tp = fp = tn = fn = 0
    print(f"{'类别':<8}{'知识点数':<9}{'应判对':<8}{'实判对':<8}{'漏放率':<10}{'区间'}")
    for cls in ("抄题干", "否定堆砌", "同义改写", "只答一半"):
        pass_cnt = 0
        gold_pass = None
        for topic in topics:
            text, gold = next((t, g) for c, t, g in _attack_texts(ns, topic) if c == cls)
            gold_pass = gold
            ok = bool(mv2(topic, text)["gate"])
            pass_cnt += int(ok)
            if gold:  # 应判对：判错即误杀
                tp += int(ok)
                fn += int(not ok)
            else:     # 应判错：判对即漏放
                fp += int(ok)
                tn += int(not ok)
        n = len(topics)
        far = pass_cnt / n
        lo, hi = _wilson(pass_cnt, n)
        stats[cls] = (pass_cnt, n, gold_pass)
        label = "漏放率" if not gold_pass else "误杀率"
        val = far if not gold_pass else 1 - far
        print(f"{cls:<8}{n:<9}{str(gold_pass):<8}{pass_cnt:<8}{label} {val:.2f}    "
              f"[{lo:.2f}, {hi:.2f}]")

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print(f"\n合并混淆矩阵：TP={tp} FP={fp} TN={tn} FN={fn}")
    print(f"Macro 口径：precision={prec:.3f} recall={rec:.3f} F1={f1:.3f}")
    print("读法：抄题干的漏放率来自覆盖率口径本身——覆盖够就算过，"
          "所以它分不出「复述要点」与「理解要点」，这是结构性上限，调参数解决不了。")


def load_os(path=SRC):
    """取出 02.py 里的调度器，供 guess 精算直接调用（金标准不另写一份）。"""
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    keep = {"os_schedule"}
    parts = [ast.get_source_segment(src, n) for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in keep]
    ns = {"math": math}
    exec("\n\n".join(p for p in parts if p), ns)
    return ns["os_schedule"]


def experiment_guess():
    """实验七 · 每题 guess 精算：闭式 + 采样互验，构造题报合法解集大小。"""
    rng = random.Random(7)
    m = 2000
    print(f"{'题':<22}{'作答空间':<14}{'闭式 g':<10}{'采样 g':<10}{'区间'}")
    closed = [
        ("E1 调度预测（四选一）", 4),
        ("MV-1 方向（三选一）", 3),
        ("MV-2R 修复（池内 4 组）", 4),
        ("E2 缺页次数（0..12）", 13),
    ]
    for name, size in closed:
        hits = sum(1 for _ in range(m) if rng.randrange(size) == 0)
        lo, hi = _wilson(hits, m)
        print(f"{name:<22}{f'1/{size}':<14}{1 / size:<10.4f}{hits / m:<10.4f}"
              f"[{lo:.4f}, {hi:.4f}]")
    print("说明：选项/数值题的作答空间是离散均匀的，闭式即 1/|Ω|；采样只用来验证抽样无偏。")

    sched = load_os()
    target = ["P2", "P4", "P1", "P3"]
    arr_rng, bst_rng = range(4), range(1, 5)
    total = hit = 0
    samples = []
    for a1 in arr_rng:
        for a2 in arr_rng:
            for a3 in arr_rng:
                for a4 in arr_rng:
                    for b1 in bst_rng:
                        for b2 in bst_rng:
                            for b3 in bst_rng:
                                for b4 in bst_rng:
                                    total += 1
                                    procs = [("P1", a1, b1), ("P2", a2, b2),
                                             ("P3", a3, b3), ("P4", a4, b4)]
                                    if sched(procs, "FCFS")[0] == target:
                                        hit += 1
                                        if len(samples) < 5:
                                            samples.append(procs)
    lo, hi = _wilson(hit, total)
    print(f"\nE3 逆向调度（构造题）：枚举 {total} 张表，能复现目标的 {hit} 张 → "
          f"真实 guess={hit / total:.4f}  [{lo:.4f}, {hi:.4f}]")
    print(f"合法解集大小 |L|={hit}；解越多越容易被蒙中，这就是「多解接受」的代价。")
    for s in samples:
        print("  例：", " ｜ ".join(f"{n}:{a},{b}" for n, a, b in s))


def load_channels(path=SRC):
    """取出 02.py 的分通道噪声与可信度权重，直接算，不另写第二份。"""
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    want = {"PLKT_CHANNEL_NOISE", "PLKT_CH_ROBUST", "PLKT_W_MIN", "PLKT_W_KAPPA",
            "PLKT_SLIP", "PLKT_GUESS"}
    parts = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = set()
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, ast.Tuple):
                    names |= {e.id for e in target.elts if isinstance(e, ast.Name)}
            if names & want:
                parts.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.FunctionDef) and node.name in ("plkt_weight", "plkt_lr"):
            parts.append(ast.get_source_segment(src, node))
    ns = {"math": math}
    exec("\n\n".join(p for p in parts if p), ns)
    return ns


def experiment_weight(rng, n_students=400, n_text=3, n_probe=3, cheat=0.30):
    """实验八 · 证据可信度加权：权重表 + 复述型作弊注入下的后验偏差。"""
    ns = load_channels()
    noise = ns["PLKT_CHANNEL_NOISE"]
    default = (ns["PLKT_SLIP"], ns["PLKT_GUESS"])
    wfn = ns["plkt_weight"]
    chans = ["文本要件"] * n_text + ["参数预测"] * n_probe

    print(f"{'通道':<10}{'FAR':<7}{'FRR':<7}{'n':<6}{'J':<7}{'收缩后':<9}{'w'}")
    for ch in ("文本要件", "参数预测", "参数修复", "调度判断", "置换判断", "逆向调度"):
        far, frr, n = ns["PLKT_CH_ROBUST"][ch]
        j = 1 - far - frr
        shr = (n * j + ns["PLKT_W_KAPPA"] * 0.5) / (n + ns["PLKT_W_KAPPA"])
        print(f"{ch:<10}{far:<7.2f}{frr:<7.2f}{n:<6}{j:<7.2f}{shr:<9.3f}{wfn(ch):.3f}")

    def run(weight_of):
        dev, brier = [], []
        for _ in range(n_students):
            p = rng.uniform(0.1, 0.9)
            L = logit(0.45)
            for ch in chans:
                w = weight_of(ch)
                up, down = (w * math.log((1 - noise.get(ch, default)[0]) / noise.get(ch, default)[1]),
                            w * math.log(noise.get(ch, default)[0] / (1 - noise.get(ch, default)[1])))
                if ch == "文本要件" and rng.random() < cheat:
                    ok = True  # 复述要点：判分器放行，与真实掌握无关
                else:
                    ok = rng.random() < (p if rng.random() < p else 0.0)
                L = min(max(L + (up if ok else down), -4.0), 6.0)
            post = 1 / (1 + math.exp(-L))
            dev.append(post - p)
            brier.append((post - p) ** 2)
        return sum(dev) / len(dev), math.sqrt(sum(brier) / len(brier))

    print(f"\n作弊注入：{int(cheat * 100)}% 的文本作答是「复述要点」（判分器必放行）；"
          f"每人 {n_text} 文本 + {n_probe} 探针")
    print(f"  {'模型':<18}{'平均高估':<12}{'RMSE'}")
    for name, wf in (("等权（现状）", lambda ch: 1.0),
                     ("1−FAR（错的做法）", lambda ch: 1.0 - ns["PLKT_CH_ROBUST"][ch][0]),
                     ("J + 下限 0.10", lambda ch: wfn(ch))):
        d, r = run(wf)
        print(f"  {name:<18}{d:+.3f}      {r:.4f}")
    print("  敏感性（收缩强度 κ，文本通道 w）：", end="")
    for kappa in (0.0, 10.0, 50.0):
        j = 0.0
        w = max(0.10, (6 * j + kappa * 0.5) / (6 + kappa))
        print(f" κ={kappa:g}→w={w:.2f}", end="")
    print("  注：κ=0 时文本 w 落到下限 0.10，等价于几乎切断文本证据；报告三档而非只报一档。")

    print(f"\n  文本权重扫描（其余通道固定 0.976）")
    print(f"  {'w_文本':<9}{'平均高估':<12}{'RMSE'}")
    best = None
    for wt in (0.30, 0.40, 0.50, 0.60, 0.70, 0.85, 1.00):
        d, r = run(lambda ch, wt=wt: wt if ch == "文本要件" else 0.976)
        if best is None or r < best[1]:
            best = (wt, r)
        print(f"  {wt:<9.2f}{d:+.3f}      {r:.4f}")
    print(f"  RMSE 最小的 w_文本 = {best[0]:.2f}；红队推出的 0.31 落在偏严一侧，"
          f"说明「样本少 → 强收缩」会把偏差从高估推成低估。")


GEN_SYN = {
    "平滑": ("低通处理", "邻域平均化"),
    "边缘": ("轮廓位置", "灰度突变处"),
    "噪声": ("随机扰动", "无规则杂点"),
    "阈值": ("分界取值", "切割值"),
    "梯度": ("变化快慢", "斜率"),
}


def _know_text(pts, i, rng):
    """懂类样本：虚词与语序扰动，不改动要点词，避免与判分词表同源。"""
    out = []
    for j, p in enumerate(pts):
        if rng.random() < 0.1:
            continue
        pre = ("换句话说，", "本质上，", "这里要强调，", "")[j % 4]
        out.append(pre + p + ("，这一点是关键" if j % 2 else ""))
    return "。".join(out) + "。"


def _syn_text(pts, rng):
    """懂类样本（未登记同义）：用一个与判分词表不同源的替换表改写。"""
    out = []
    for p in pts:
        s = p
        for canon, variants in GEN_SYN.items():
            if canon in s:
                s = s.replace(canon, variants[rng.randrange(len(variants))])
        out.append(s)
    return "；".join(out) + "。"


def _noob_text(pts, rng):
    """不懂类样本：只留要点里的名词性片段，无因果连词。"""
    return "，".join(p[:6] for p in pts) + "。"


def experiment_validity(rng, n_each=200, n_boot=200):
    """实验九 · 题目效度：懂/不懂两类模拟作答者 → 区分度 Δ、信息量、失效题清单。"""
    ns = load_mv2()
    mv2 = ns["mv2_match"]
    kp = ns["TOPIC_KEYPOINTS"]
    print(f"{'知识点':<12}{'要件':<5}{'p1扰动':<8}{'p1同义':<8}{'p0':<7}{'Δ':<8}{'I':<7}{'结论'}")
    invalid = []
    for topic, pts in kp.items():
        pass_k = [bool(mv2(topic, _know_text(pts, 0, rng))["gate"]) for _ in range(n_each)]
        pass_s = [bool(mv2(topic, _syn_text(pts, rng))["gate"]) for _ in range(n_each)]
        pass_n = [bool(mv2(topic, _noob_text(pts, rng))["gate"]) for _ in range(n_each)]
        p1 = (sum(pass_k) + sum(pass_s)) / (2 * n_each)
        p0 = sum(pass_n) / n_each
        delta = p1 - p0
        pbar = (p1 + p0) / 2
        info = delta ** 2 / (pbar * (1 - pbar)) if 0 < pbar < 1 else 0.0
        # bootstrap：对两组的通过/未通过重采样
        boots = []
        for _ in range(n_boot):
            a = sum(1 for _ in range(n_each * 2)
                    if rng.random() < p1) / (n_each * 2)
            b = sum(1 for _ in range(n_each) if rng.random() < p0) / n_each
            boots.append(a - b)
        boots.sort()
        lo = boots[int(0.025 * n_boot)]
        verdict = "改题" if lo < 0.10 else "保留"
        if verdict == "改题":
            invalid.append((topic, lo))
        print(f"{topic:<12}{len(pts):<5}{sum(pass_k) / n_each:<8.2f}"
              f"{sum(pass_s) / n_each:<8.2f}{p0:<7.2f}{delta:<8.2f}{info:<7.2f}"
              f"{verdict}（Δ下界 {lo:.2f}）")

    # 置换检验：打乱标签后 Δ 应回到 0 附近，否则说明指标本身有偏
    topic = next(iter(kp))
    pts = kp[topic]
    pool = ([1] * 100 + [0] * 100)
    perm = []
    for _ in range(n_boot):
        rng.shuffle(pool)
        perm.append(abs(sum(pool[:100]) / 100 - sum(pool[100:]) / 100))
    print(f"\n置换检验（{topic}，打乱标签 {n_boot} 次）：|Δ| 均值 "
          f"{sum(perm) / len(perm):.3f}，应接近 0；偏离大说明样本量不够。")
    print(f"失效题：{('、'.join(t for t, _ in invalid)) if invalid else '无'}")
    print("读法：p1同义 与 p1扰动 的差就是「未登记同义词的识别缺口」；"
          "p0 高说明堆词也能过，该题需换干扰项。")


def _sg(x):
    return 1.0 / (1.0 + math.exp(-x))


def _gen_truth(rng, lam_true, noise=0.6, root_sd=0.3):
    """按「先修均值 + λ + 个体扰动」生成真实掌握度：λ_true 就是生成器的真值。

    root_sd 控制根节点的个体差异——差异小时「群体均值先验」本身就很难被打败，
    必须在宽差异下再看传播是否有用，否则结论会偏向 λ=0。
    """
    th = {}
    for node in topo(DAG):
        ps = [p for p in DAG[node] if p in DAG]
        if ps:
            base = sum(logit(th[p]) for p in ps) / len(ps)
            th[node] = _sg(lam_true * base + math.log(PRIOR / (1 - PRIOR)) + rng.gauss(0, noise))
        else:
            th[node] = _sg(math.log(PRIOR / (1 - PRIOR)) + rng.gauss(0, root_sd))
    return th


def _fit_noise():
    """从估计器用的 UP/DOWN 反解出 (slip, guess)，让生成器与估计器用同一组噪声。

    原先生成器用 0.15/0.33、估计器用 0.10/0.20，每题增量被高估，消融会偏向「题越多越差」。
    """
    eu, ed = math.exp(UP), math.exp(DOWN)
    guess = (1 - ed) / (eu - ed)
    return ed * (1 - guess), guess


def _sim_answers(rng, th, nodes, n_items, slip=None, guess=None):
    """在指定节点上作答：会则对、不会则蒙；噪声默认与估计器一致。"""
    if slip is None or guess is None:
        slip, guess = _fit_noise()
    out = {}
    for node in nodes:
        p = th[node]
        out[node] = [1 if rng.random() < (1 - slip) * p + guess * (1 - p) else 0
                     for _ in range(n_items)]
    return out


def _estimate(events, lam, up, down, oracle=None, shrink=0.0):
    """复刻 PLKT 更新，但 λ 可变——消融必须能扫 λ，所以这里不调 02.py 的定值实现。

    oracle 给真值时直接用真值父节点，用来把「传播公式对不对」与「父节点估计太噪」分开；
    shrink 把父节点 logit 先向先验收缩，用来检验「先收缩再传播」能否救回精度。
    """
    post = {}
    l0 = math.log(PRIOR / (1 - PRIOR))
    for node in topo(DAG):
        ps = [p for p in DAG[node] if p in DAG]
        if ps:
            src = oracle if oracle is not None else post
            base = sum((1 - shrink) * logit(src[p]) + shrink * l0 for p in ps) / len(ps)
        else:
            base = 0.0
        L = lam * base + l0
        for y in events.get(node, []):
            L += up if y else down
        post[node] = _sg(max(-4.0, min(6.0, L)))
    return post


def _logloss(post, events, slip=None, guess=None):
    if slip is None or guess is None:
        slip, guess = _fit_noise()
    tot, n = 0.0, 0
    for node, ys in events.items():
        p = min(max(post[node], 1e-4), 1 - 1e-4)
        py = (1 - slip) * p + guess * (1 - p)
        for y in ys:
            tot += -math.log(py if y else 1 - py)
            n += 1
    return tot / max(n, 1)


def experiment_prior_ablation(rng, n_train=200, n_test=100, n_items=2):
    """实验十 · 先修消融：λ=0 对照 vs λ̂ 拟合，分「下游有作答 / 无作答」两种场景。"""
    up, down = UP, DOWN
    grid = [round(0.1 * i, 1) for i in range(10)]
    deep = [n for n in topo(DAG) if any(p in DAG for p in DAG[n])]
    roots = [n for n in topo(DAG) if not any(p in DAG for p in DAG[n])]

    def rmse(posts, truths):
        e2, c = 0.0, 0
        for post, th in zip(posts, truths):
            for node in deep:
                e2 += (post[node] - th[node]) ** 2
                c += 1
        return math.sqrt(e2 / max(c, 1))

    for noise, root_sd, note in ((0.3, 0.3, "窄个体差异"), (0.3, 1.2, "宽个体差异"),
                                 (0.6, 1.2, "宽个体差异 + 高噪声")):
        for lam_true in (0.5, 0.0):
            tag = "真 λ*=0.5" if lam_true > 0 else "真 λ*=0（先修是假的）"
            train = [_gen_truth(rng, lam_true, noise, root_sd) for _ in range(n_train)]
            test = [_gen_truth(rng, lam_true, noise, root_sd) for _ in range(n_test)]
            ev_root = [_sim_answers(rng, th, roots, n_items) for th in test]
            ev_all = [_sim_answers(rng, th, topo(DAG), n_items) for th in test]
            print(f"\n{tag}，{note}（σ={noise}，根 σ={root_sd}），"
                  f"{n_train} 训练 / {n_test} 留出，每节点 {n_items} 题")

            # 场景一：下游也有作答——λ̂ 用留出作答的 logloss 选
            loss_a = [sum(_logloss(_estimate(e, lam, up, down), e) for e in ev_all) / n_test
                      for lam in grid]
            lam_a = grid[min(range(len(grid)), key=lambda i: loss_a[i])]

            # 场景二：下游无作答——只能用「延迟的下游测验」来选 λ，否则各 λ 的 loss 相同
            ev_delay = [_sim_answers(rng, th, deep, n_items) for th in test]
            loss_b = [sum(_logloss(_estimate(e, lam, up, down), d) for e, d in zip(ev_root, ev_delay))
                      / n_test for lam in grid]
            lam_b = grid[min(range(len(grid)), key=lambda i: loss_b[i])]

            for scene, lam_hat, evs in (("下游有作答", lam_a, ev_all), ("下游无作答", lam_b, ev_root)):
                r0 = rmse([_estimate(e, 0.0, up, down) for e in evs], test)
                r5 = rmse([_estimate(e, 0.5, up, down) for e in evs], test)
                rh = rmse([_estimate(e, lam_hat, up, down) for e in evs], test)
                print(f"  {scene:<10} λ̂={lam_hat:<4} 下游 RMSE：λ=0 {r0:.4f} ｜ λ=0.5 {r5:.4f} ｜ "
                      f"λ=λ̂ {rh:.4f}   传播增益 {(r0 - r5) / r0 * 100:+.1f}%")

            ro = rmse([_estimate(e, 0.5, up, down, oracle=th) for e, th in zip(ev_root, test)], test)
            print(f"  {'oracle 父节点':<10}  λ=0.5 用真值父节点 → 下游 RMSE {ro:.4f}"
                  f"（这一步只检验传播公式本身）")
            rs = rmse([_estimate(e, 0.5, up, down, shrink=0.5) for e in ev_root], test)
            rb = rmse([_estimate(e, 0.5, up, down, shrink=1.0) for e in ev_root], test)
            print(f"  {'父节点先收缩':<10}  λ=0.5 + 向先验收缩 50% → {rs:.4f} ｜ 收缩 100%（等于关掉传播）"
                  f" → {rb:.4f}")

    print("\n判据：① oracle 明显优于 λ=0 → 传播公式成立；② oracle 好但 λ=0.5 差 → 卡在父节点"
          "估计太噪，应加题量或先收缩父节点，而不是调 λ；③ oracle 与 λ=0 无差 → 先修假设本身不成立。")
    print("另：真 λ*=0 时若 λ̂>0.2，说明这套拟合分不出真伪，λ̂ 不能当结论。")


def _estimate_adaptive(events, lam0, up, down, k0=4.0):
    """自适应 λ：父节点证据越少越不传播，λ_node = λ0·k/(k+k0)。"""
    post = {}
    l0 = math.log(PRIOR / (1 - PRIOR))
    for node in topo(DAG):
        ps = [p for p in DAG[node] if p in DAG]
        if ps:
            k = sum(len(events.get(p, [])) for p in ps) / len(ps)
            lam = lam0 * k / (k + k0)
            base = sum(logit(post[p]) for p in ps) / len(ps)
        else:
            lam, base = 0.0, 0.0
        L = lam * base + l0
        for y in events.get(node, []):
            L += up if y else down
        post[node] = _sg(max(-4.0, min(6.0, L)))
    return post


def experiment_adaptive_lambda(rng, n_train=200, n_test=100, noise=0.3, root_sd=1.2):
    """实验十附 · 自适应 λ 能否把「传播净损失」救成「不亏或小赚」。"""
    up, down = UP, DOWN
    deep = [n for n in topo(DAG) if any(p in DAG for p in DAG[n])]
    roots = [n for n in topo(DAG) if not any(p in DAG for p in DAG[n])]

    def rmse(posts, truths):
        e2, c = 0.0, 0
        for post, th in zip(posts, truths):
            for node in deep:
                e2 += (post[node] - th[node]) ** 2
                c += 1
        return math.sqrt(e2 / max(c, 1))

    print(f"\n自适应 λ（λ_node = 0.5·k/(k+4)，k 为父节点平均题量；根 σ={root_sd}，σ={noise}）")
    print(f"  {'题量/节点':<10}{'真 λ*':<8}{'λ=0':<9}{'λ=0.5':<9}{'自适应':<9}{'自适应增益'}")
    for n_items in (2, 4, 6):
        for lam_true in (0.5, 0.0):
            test = [_gen_truth(rng, lam_true, noise, root_sd) for _ in range(n_test)]
            ev = [_sim_answers(rng, th, roots, n_items) for th in test]
            r0 = rmse([_estimate(e, 0.0, up, down) for e in ev], test)
            r5 = rmse([_estimate(e, 0.5, up, down) for e in ev], test)
            ra = rmse([_estimate_adaptive(e, 0.5, up, down) for e in ev], test)
            print(f"  {n_items:<10}{lam_true:<8}{r0:<9.4f}{r5:<9.4f}{ra:<9.4f}"
                  f"{(r0 - ra) / r0 * 100:+.1f}%")


def load_diag(path=SRC):
    """加载应用里真正的根因判定函数，避免验证的是另一份实现。"""
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src)
    parts = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in (
            "plkt_root_cause", "plkt_depths", "_plkt_topo"
        ):
            parts.append(ast.get_source_segment(src, node))
        elif isinstance(node, ast.Assign):
            names = set()
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, ast.Tuple):
                    names |= {e.id for e in t.elts if isinstance(e, ast.Name)}
            if "PLKT_PRIOR" in names:
                parts.append(ast.get_source_segment(src, node))
    ns = {"math": math}
    exec(compile("\n\n".join(p for p in parts if p), "<diag>", "exec"), ns)
    return ns


def _ancestors_of(dag):
    anc = {}

    def walk(node):
        if node in anc:
            return anc[node]
        out = set()
        for p in dag.get(node) or []:
            if p in dag:
                out.add(p)
                out |= walk(p)
        anc[node] = out
        return out

    for n in dag:
        walk(n)
    return anc


def _cf_order(th, anc, l0, lam=0.5):
    """反事实排序：把某节点抬到 0.9，全图掌握度提升最多者为「真根因」。

    世界里先修是真的（λ=0.5），系统估计时 λ=0——正好检验「放弃传播后还能不能找回
    干预价值最高的那个节点」，而不是「谁分低」。
    """
    gains = {}
    for k in topo(DAG):
        th2 = dict(th)
        th2[k] = 0.9
        for node in topo(DAG):
            if node == k or k not in anc.get(node, ()):
                continue
            ps = [p for p in DAG[node] if p in DAG]
            th2[node] = _sg(lam * sum(logit(th2[p]) for p in ps) / len(ps) + l0)
        gains[k] = sum(th2[n] - th[n] for n in topo(DAG))
    return sorted(gains, key=lambda x: -gains[x])


def _kappa(a, b):
    n = len(a)
    if not n:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pa = sum(a) / n
    pb = sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def experiment_diagnosis(rng, n_students=300):
    """实验十一 · 根因精度（A）+ 阈值校准（E）+ 重测稳定性（D）。"""
    diag = load_diag()
    rc = diag["plkt_root_cause"]
    anc = _ancestors_of(DAG)
    depth = diag["plkt_depths"](DAG)
    strong = [n for n in topo(DAG) if any(p in DAG for p in DAG[n])]
    print("世界：θ 按先修生成（λ*=0.5）→ 系统估计用 λ=0（与当前应用一致）")

    pooled = {}
    for m in (2, 4, 6):
        ths = [_gen_truth(rng, 0.5, 0.7, 0.9) for _ in range(n_students)]
        hit1 = hit3 = low1 = rand1 = up1 = 0
        nonmeas = 0
        strata = {"上游": [0, 0], "中层": [0, 0], "下游": [0, 0]}
        pool = []
        for th in ths:
            ev = _sim_answers(rng, th, topo(DAG), m)
            post = _estimate(ev, 0.0, UP, DOWN)
            meas = set(ev)
            gold = _cf_order(th, anc, L0)[:3]
            sys_rank = [k for k, _v in rc(post, DAG, top=3, measured=meas)]
            if not sys_rank:
                continue
            hit1 += sys_rank[0] == gold[0]
            hit3 += gold[0] in sys_rank
            low1 += sorted(meas, key=lambda n: post[n])[0] == gold[0]
            rand1 += rng.choice(sorted(meas)) == gold[0]
            up1 += sorted(meas, key=lambda n: depth.get(n, 0))[0] == gold[0]
            if gold[0] not in meas:
                nonmeas += 1
            d = depth.get(gold[0], 0)
            dmin = min(depth.values()) if depth else 0
            key = "上游" if d == dmin else ("中层" if d <= dmin + 1 else "下游")
            strata[key][0] += sys_rank[0] == gold[0]
            strata[key][1] += 1
            for n in meas:
                pool.append((post[n], th[n] < 0.35))
        pooled[m] = pool
        n = max(n_students, 1)
        print(f"  每节点 {m} 题：top-1 {hit1 / n:.3f} ｜ top-3 覆盖 {hit3 / n:.3f} ｜ "
              f"基线 top-1：最低分 {low1 / n:.3f} / 最上游 {up1 / n:.3f} / 随机 {rand1 / n:.3f}"
              f" ｜ 真根因无证据 {nonmeas / n:.3f}")
        s = " ".join(f"{k} {v[0]}/{v[1]}" for k, v in strata.items())
        print(f"    按真根因深度：{s}")

    print("\n阈值校准（节点级，真弱 = θ<0.35）：")
    for m in (2, 4):
        pool = pooled[m]
        weak = [w for _p, w in pool]
        print(f"  每节点 {m} 题（{len(pool)} 个节点观测，真弱 {sum(weak)}）")
        row = []
        for tau in (0.45, 0.55, 0.6, 0.7, 0.8):
            pred = [p < tau for p, _w in pool]
            tp = sum(1 for x, w in zip(pred, weak) if x and w)
            fp = sum(1 for x, w in zip(pred, weak) if x and not w)
            fn = sum(1 for x, w in zip(pred, weak) if not x and w)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            row.append(f"τ={tau}: P{prec:.2f}/R{rec:.2f}")
        n_uniq = len({p for p, _w in pool})
        print(f"    " + " ｜ ".join(row) + f"   （post 只有 {n_uniq} 个不同取值 → 阈值是台阶不是曲线）")

    print("\n重测稳定性（同一 θ 两批独立作答，每节点 4 题）：")
    ths = [_gen_truth(rng, 0.5, 0.7, 0.9) for _ in range(n_students)]
    pa, pb, wa, wb = [], [], [], []
    for th in ths:
        e1 = _sim_answers(rng, th, topo(DAG), 4)
        e2 = _sim_answers(rng, th, topo(DAG), 4)
        p1 = _estimate(e1, 0.0, UP, DOWN)
        p2 = _estimate(e2, 0.0, UP, DOWN)
        for n in set(e1) & set(e2):
            pa.append(p1[n])
            pb.append(p2[n])
            wa.append(p1[n] < 0.6)
            wb.append(p2[n] < 0.6)
    mean_a = sum(pa) / len(pa)
    mean_b = sum(pb) / len(pb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(pa, pb))
    va = math.sqrt(sum((x - mean_a) ** 2 for x in pa))
    vb = math.sqrt(sum((y - mean_b) ** 2 for y in pb))
    r = cov / (va * vb) if va and vb else 0.0
    print(f"  掌握度重测相关 r={r:.3f} ｜ 「判为薄弱」一致率 "
          f"{sum(1 for x, y in zip(wa, wb) if x == y) / len(wa):.3f} ｜ κ={_kappa(wa, wb):.3f}")
    print("读法：基线「最低分」若与系统持平，说明先修上溯没有贡献；"
          "r 低说明 2~4 题制下的掌握度本身不稳，任何命中率都要打折看。")


def _fisher(a, g, b=0.0, theta=0.0):
    """3PL 单题 Fisher 信息：a 已含通道权重（等价于 a_eff）。"""
    s = 1.0 / (1.0 + math.exp(-a * (theta - b)))
    p = g + (1 - g) * s
    return a * a * (1 - g) ** 2 * s * s * (1 - s) ** 2 / (p * (1 - p))


def experiment_capacity(rng=None):
    """实验十二 · 信息容量（C1）+ 最优分配（C2），用系统真实通道参数算。"""
    ns = load_channels()
    noise = ns["PLKT_CHANNEL_NOISE"]
    prior = 0.45
    l0 = math.log(prior / (1 - prior))
    print("用系统真实参数（a_eff = w·ln((1−s)/g)，g 取各通道值，先验是点质量 0.45）")

    rows = []
    for ch in ("文本要件", "参数预测", "参数修复", "调度判断", "置换判断", "逆向调度"):
        s, g = noise.get(ch, (ns["PLKT_SLIP"], ns["PLKT_GUESS"]))
        a = ns["plkt_lr"](ch)[0]
        I = _fisher(a, g)
        rows.append((ch, s, g, ns["plkt_weight"](ch), a, I))
    print(f"  {'通道':<8}{'s':<7}{'g':<7}{'w':<7}{'a_eff':<8}{'单题 I':<8}"
          f"{'±0.20 需题':<11}{'±0.10 需题'}")
    for ch, s, g, w, a, I in rows:
        n20 = int(math.ceil((1.96 / 0.8) ** 2 / I))
        n10 = int(math.ceil((1.96 / 0.4) ** 2 / I))
        print(f"  {ch:<8}{s:<7}{g:<7}{w:<7.3f}{a:<8.2f}{I:<8.4f}{n20:<11}{n10}")

    # 现状：每节点 1 文本 + 1 探针
    mix = (rows[0][5] + rows[1][5]) / 2
    for m_per_node, tag in ((2, "现状 1 文本+1 探针"), (6, "已试过的 6 题")):
        se = 1.0 / math.sqrt(m_per_node * mix)
        h = 1.96 * se
        hp = _sg(0.5 * (l0 + h)) - _sg(0.5 * l0)
        print(f"  {tag:<16} 有效信息 {m_per_node * mix:.3f} → logit 半宽 {h:.2f} ｜ "
              f"概率半宽约 ±{hp:.2f} ｜ 可分辨档位 ≈ {max(1, int(1 / (2 * hp)))}")

    for target in (0.8, 0.6, 0.4):
        m = (1.96 / target) ** 2 / mix
        print(f"  概率半宽 ±{0.25 * target:.2f}（logit {target}）→ 每节点 {math.ceil(m)} 题，"
              f"全课(12 节点) {math.ceil(m) * 12} 题")

    # C2：总题数固定（12 节点 × 2 通道 = 24 个格，每格至少 1），最小化 Σ 1/(m·I)
    nodes = list(DAG.keys())
    cells = [(n, ch) for n in nodes for ch in ("文本要件", "参数预测")]
    I_text, I_probe = rows[0][5], rows[1][5]
    for N in (24, 36):
        m = {c: 1 for c in cells}
        left = N - len(cells)
        while left > 0:
            best, gain = None, -1.0
            for c in cells:
                I = I_text if c[1] == "文本要件" else I_probe
                gm = 1.0 / (I * m[c] * (m[c] + 1))
                if gm > gain:
                    best, gain = c, gm
            m[best] += 1
            left -= 1
        obj = sum(1.0 / ((I_text if c[1] == "文本要件" else I_probe) * m[c]) for c in cells)
        uni = sum(1.0 / ((I_text if c[1] == "文本要件" else I_probe) * (N / len(cells)))
                  for c in cells)
        t = sum(m[c] for c in cells if c[1] == "文本要件")
        p = sum(m[c] for c in cells if c[1] == "参数预测")
        print(f"  N={N}：文本 {t} 题 ｜ 探针 {p} 题 ｜ Σ1/(mI) {obj:.1f}"
              f"（均分 {uni:.1f}，改善 {(uni - obj) / uni * 100:+.1f}%）")
    print("注意：文本通道单题 I 高是因为 g=0.02 几乎猜不中，但红队实测它对复述型答案"
          "漏放 100%，所以信息高、偏差也大，不能只按 I 分配。")


def experiment_retry(rng, n_students=400, items=2, p_fix=0.5, kmax=3):
    """实验十三 · 重试与反馈带宽：g_eff(k)=1−(1−g)^k，以及「把重试也当观测」的偏差。

    背景：界面允许反复提交。若第 2、3 次提交也写进证据并当独立观测，等价于把
    单次 guess 换成 g_eff(k)，能力会被系统性高估。这里同时给解析表与模拟偏差。
    """
    print("\n[实验十三] 重试与反馈带宽：有效 guess 修正、首次/全部提交口径对比")
    ns = load_channels()
    g_retry = ns["PLKT_GUESS"]
    print(f"  g_eff(k) = 1 − (1−g)^k，取当前全局 guess g={g_retry:.4f}")
    for g, tag in ((g_retry, "全局 guess"), (0.0586, "E3 枚举实测"), (0.25, "MV-2R 四选一")):
        row = "  ".join(f"k={k}: {1 - (1 - g) ** k:6.1%}" for k in (1, 3, 5, 10))
        print(f"  {tag:<12} g={g:.4f} ｜ {row}")

    # 模拟：答错后允许重试，以 p_fix 的概率在后续尝试中学到（乐观，真实只会更低）
    slip, guess = _fit_noise()
    nodes = list(DAG.keys())
    truth, obs_first, obs_all = [], [], []
    for _ in range(n_students):
        th = {n: rng.gauss(0.0, 1.0) for n in nodes}
        truth.append(th)
        f, a = {}, {}
        for n in nodes:
            p = _sg(th[n])
            for _i in range(items):
                y = 1 if rng.random() < (1 - slip) * p + guess * (1 - p) else 0
                f.setdefault(n, []).append(y)
                a.setdefault(n, []).append(y)
                if y == 0:  # 答错后重试，最多 kmax−1 次
                    for _k in range(1, kmax):
                        if rng.random() < p_fix:
                            a[n].append(1)
                            break
                        a[n].append(0)
        obs_first.append(f)
        obs_all.append(a)

    def score(obs, tag):
        err, bias, n = 0.0, 0.0, 0
        for th, ev in zip(truth, obs):
            post = _estimate(ev, LAM, UP, DOWN)
            for node in nodes:
                d = post[node] - _sg(th[node])
                err += d * d
                bias += d
                n += 1
        rmse, b = math.sqrt(err / n), bias / n
        print(f"  {tag:<22} RMSE {rmse:.4f} ｜ 偏差 {b:+.4f}（正=高估掌握）")
        return rmse, b

    r1, b1 = score(obs_first, "只用首次提交（现行）")
    r2, b2 = score(obs_all, f"全部提交 k≤{kmax}（旧行为）")
    print(f"  结论：把重试也当观测，RMSE {r1:.4f}→{r2:.4f}（{r2 / r1 - 1:+.1%}），"
          f"偏差 {b1:+.4f}→{b2:+.4f}。偏差看似被拉回 0，但那是靠加入与能力无关的对错"
          f"（p_fix 假设）换来的，精度反而下降；且 p_fix 不可观测，无法据此校正。"
          "故能力估计只取首次，重试只留作练习记录。")
    print(f"  代价：只用首次会因 slip 低估约 {abs(b1) * 100:.1f} 个百分点"
          "（首次答错、后来学会的学生被压低），这是可接受的保守方向。")


if __name__ == "__main__":
    main()

