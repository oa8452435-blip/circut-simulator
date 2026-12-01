"""
محاكي الدوائر الكهربائية - Python (Tkinter + NumPy)

الاستخدام:
    python circuit_simulator.py

المتطلبات:
    pip install numpy
"""
import math
import numpy as np

try:
    import tkinter as tk
    from tkinter import simpledialog, messagebox
except ImportError:  # عشان نقدر نختبر الحل بدون واجهة
    tk = None
    simpledialog = None

GRID = 40
R_SWITCH_CLOSED = 1e-6   # مفتاح مقفول = مقاومة صغيرة جدًا
R_SWITCH_OPEN = 1e9      # مفتاح مفتوح = مقاومة كبيرة جدًا
HUGE_CURRENT = 1e4       # أي تيار أكبر من كده غالبًا قصر دائرة


# ----------------------------------------------------------------------
#  أدوات مساعدة
# ----------------------------------------------------------------------
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, k):
        self.parent.setdefault(k, k)
        while self.parent[k] != k:
            self.parent[k] = self.parent[self.parent[k]]
            k = self.parent[k]
        return k

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def on_segment(p, a, b):
    """هل النقطة p واقعة على القطعة a-b؟ (إحداثيات صحيحة على الشبكة)"""
    (px, py), (ax, ay), (bx, by) = p, a, b
    if (bx - ax) * (py - ay) - (by - ay) * (px - ax) != 0:
        return False
    return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)


def dist_to_segment(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def fmt(x, unit):
    ax = abs(x)
    if ax < 1e-12:
        return f"0 {unit}"
    if ax >= 1000:
        return f"{x / 1000:.4g} k{unit}"
    if ax >= 1:
        return f"{x:.4g} {unit}"
    if ax >= 1e-3:
        return f"{x * 1e3:.4g} m{unit}"
    return f"{x * 1e6:.4g} µ{unit}"


# ----------------------------------------------------------------------
#  الحل: Modified Nodal Analysis
# ----------------------------------------------------------------------
def solve_mna(components):
    """
    بيحل الدائرة ويرجّع dict فيه:
      error     : رسالة خطأ أو None
      warnings  : قائمة تحذيرات
      nodes     : {اسم العقدة: الجهد}
      point_name: {(x,y): اسم العقدة} للنقاط المحلولة
      elem      : {رقم العنصر: {"v": فرق الجهد x1->x2, "i": التيار x1->x2}}

    اتجاه التيار الموجب دايمًا من الطرف 1 (x1) للطرف 2 (x2).
    البطارية: x1 هو السالب و x2 هو الموجب.
    """
    uf = UnionFind()

    for c in components:
        uf.find((c["x1"], c["y1"]))
        if c["type"] != "ground":
            uf.find((c["x2"], c["y2"]))

    # الأسلاك: بتوصّل طرفيها + أي نقطة (طرف عنصر) واقعة على السلك
    for c in components:
        if c["type"] == "wire":
            a, b = (c["x1"], c["y1"]), (c["x2"], c["y2"])
            uf.union(a, b)
            for p in list(uf.parent):
                if on_segment(p, a, b):
                    uf.union(p, a)

    grounds = {uf.find((c["x1"], c["y1"])) for c in components if c["type"] == "ground"}
    if not grounds:
        return {"error": "الدائرة محتاجة أرضي (GND). ضيف عنصر أرضي على أي نقطة في الدائرة."}

    def key(n):
        return "GND" if n in grounds else n

    elems = []  # (رقم العنصر, النوع, عقدة1, عقدة2)
    for i, c in enumerate(components):
        if c["type"] in ("resistor", "battery", "switch"):
            elems.append((i, c["type"],
                          key(uf.find((c["x1"], c["y1"]))),
                          key(uf.find((c["x2"], c["y2"])))))

    # حلقة بطاريات مثالية (أو بطارية متقصّرة بسلك) = مفيش حل
    loop = UnionFind()
    for i, t, n1, n2 in elems:
        if t == "battery":
            if loop.find(n1) == loop.find(n2):
                return {"error": "في قصر دائرة على بطارية (بطارية متوصلة بسلك أو بحلقة بطاريات بدون مقاومة)."}
            loop.union(n1, n2)

    # العقد اللي ليها مسار للأرضي بس هي اللي بتتحل
    adj = {}
    for i, t, n1, n2 in elems:
        if t == "switch" and not components[i].get("closed", True):
            continue
        adj.setdefault(n1, set()).add(n2)
        adj.setdefault(n2, set()).add(n1)
    reach, stack = {"GND"}, ["GND"]
    while stack:
        for nb in adj.get(stack.pop(), ()):
            if nb not in reach:
                reach.add(nb)
                stack.append(nb)

    included = [e for e in elems if e[2] in reach and e[3] in reach]
    unknown = sorted(k for k in reach if k != "GND")
    idx = {k: j for j, k in enumerate(unknown)}
    batts = [e for e in included if e[1] == "battery"]
    N, M = len(unknown), len(batts)

    x = np.zeros(N + M)
    if N + M > 0:
        A = np.zeros((N + M, N + M))
        z = np.zeros(N + M)
        for i, t, n1, n2 in included:
            a, b = idx.get(n1, -1), idx.get(n2, -1)
            if t in ("resistor", "switch"):
                c = components[i]
                if t == "resistor":
                    r = max(c["value"], 1e-9)
                else:
                    r = R_SWITCH_CLOSED if c.get("closed", True) else R_SWITCH_OPEN
                g = 1.0 / r
                if a >= 0:
                    A[a, a] += g
                if b >= 0:
                    A[b, b] += g
                if a >= 0 and b >= 0:
                    A[a, b] -= g
                    A[b, a] -= g
        for k, (i, t, n1, n2) in enumerate(batts):
            a, b = idx.get(n1, -1), idx.get(n2, -1)  # a = سالب ، b = موجب
            row = N + k
            if b >= 0:
                A[b, row] += 1
                A[row, b] += 1
            if a >= 0:
                A[a, row] -= 1
                A[row, a] -= 1
            z[row] = components[i]["value"]
        try:
            x = np.linalg.solve(A, z)
        except np.linalg.LinAlgError:
            return {"error": "الدائرة مش قابلة للحل (مصفوفة شاذة). راجع التوصيلات: غالبًا في بطاريات متوازية أو قصر."}
        if not np.all(np.isfinite(x)):
            return {"error": "الحل طلع قيم غير منطقية. راجع التوصيلات."}

    def volt(n):
        n = key(n)
        if n == "GND":
            return 0.0
        return float(x[idx[n]]) if n in idx else None

    # أسماء العقد
    names, point_name, nodes = {}, {}, {}
    counter = 0
    for c in components:
        pts = [(c["x1"], c["y1"])]
        if c["type"] != "ground":
            pts.append((c["x2"], c["y2"]))
        for p in pts:
            n = key(uf.find(p))
            if n not in reach:
                continue
            if n not in names:
                if n == "GND":
                    names[n] = "GND"
                else:
                    counter += 1
                    names[n] = f"N{counter}"
                nodes[names[n]] = volt(n)
            point_name[p] = names[n]

    elem, warnings = {}, []
    included_ids = {e[0] for e in included}
    batt_pos = {e[0]: k for k, e in enumerate(batts)}
    for i, t, n1, n2 in included:
        v = volt(n1) - volt(n2)
        c = components[i]
        if t == "resistor":
            cur = v / max(c["value"], 1e-9)
        elif t == "switch":
            cur = v / (R_SWITCH_CLOSED if c.get("closed", True) else R_SWITCH_OPEN)
        else:
            v = c["value"]
            cur = -float(x[N + batt_pos[i]])   # موجب = البطارية بتدّي تيار
            v = -v                              # فرق الجهد x1->x2 للبطارية (سالب → موجب)
        elem[i] = {"v": v, "i": cur}

    if any(abs(e["i"]) > HUGE_CURRENT for e in elem.values()):
        warnings.append("تيار ضخم جدًا: غالبًا في قصر دائرة.")
    dangling = [i for (i, t, _, _) in elems if i not in included_ids and t != "switch"]
    if dangling:
        warnings.append("في عناصر مالهاش مسار للأرضي (اتجاهلتها وتيارها صفر).")

    return {"error": None, "warnings": warnings, "nodes": nodes,
            "point_name": point_name, "elem": elem}


def equivalent_resistances(components):
    """
    المقاومة المكافئة اللي كل بطارية "شايفاها" (من طرفيها).
    الطريقة: بنخلّي البطارية دي 1V وباقي البطاريات 0V (قصر) ونحل بنفس MNA،
    وبعدين R = 1 / التيار. بتشتغل على أي توصيل (توالي، توازي، مختلط، جسور).
    بترجّع {رقم البطارية: R بالأوم} أو None لو الدائرة مفتوحة (مقاومة لا نهائية).
    """
    out = {}
    for k, c in enumerate(components):
        if c["type"] != "battery":
            continue
        test = []
        for j, d in enumerate(components):
            d2 = dict(d)
            if d["type"] == "battery":
                d2["value"] = 1.0 if j == k else 0.0
            test.append(d2)
        res = solve_mna(test)
        if res.get("error") or k not in res["elem"]:
            continue
        i = res["elem"][k]["i"]
        out[k] = None if abs(i) < 1e-8 else 1.0 / i
    return out


def solve_unknown_resistor(components, idx, target_current, mode="self"):
    """
    بيحسب قيمة المقاومة المجهولة components[idx] من تيار مقاس.
      mode="self"    : التيار المقاس هو المار في المقاومة المجهولة نفسها.
      mode="battery" : التيار المقاس هو تيار البطارية الكلي (أول بطارية).
    بيرجّع (R, None) أو (None, رسالة_خطأ). الحل بالتنصيف (bisection) فوق حل MNA،
    فبيشتغل على أي توصيل (توالي/توازي/مختلط/جسور).
    """
    target = abs(target_current)
    if target <= 0:
        return None, "التيار لازم يكون أكبر من صفر."
    batt_idx = next((i for i, c in enumerate(components) if c["type"] == "battery"), None)
    if mode == "battery" and batt_idx is None:
        return None, "مفيش بطارية في الدائرة."

    def current_at(r):
        test = [dict(c) for c in components]
        test[idx]["value"] = r
        res = solve_mna(test)
        if res.get("error"):
            return None, res["error"]
        key = idx if mode == "self" else batt_idx
        e = res["elem"].get(key)
        if e is None:
            return None, "المقاومة أو البطارية مش متوصلة بالأرضي."
        return abs(e["i"]), None

    lo, hi = 1e-4, 1e9
    i_lo, err = current_at(lo)
    if err:
        return None, err
    i_hi, err = current_at(hi)
    if err:
        return None, err
    if not (i_hi <= target <= i_lo):
        if target > i_lo:
            return None, f"التيار ده أكبر من أقصى تيار ممكن في الدائرة دي ({fmt(i_lo, 'A')})."
        return None, "التيار ده أقل من أقل تيار ممكن في الدائرة دي (الدائرة شبه مفتوحة)."

    # التيار بيقل كل ما المقاومة تزيد: تنصيف على مقياس لوغاريتمي
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        i_mid, err = current_at(mid)
        if err:
            return None, err
        if i_mid > target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-12:
            break
    return math.sqrt(lo * hi), None


# ----------------------------------------------------------------------
#  الواجهة
# ----------------------------------------------------------------------
class CircuitSimulatorPro:
    def __init__(self, root):
        self.root = root
        self.root.title("محاكي الدوائر الكهربائية الاحترافي - Python")
        self.root.geometry("1100x680")
        self.root.configure(bg="#1e1e2e")
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(500, lambda: self.root.attributes("-topmost", False))

        self.tool = "wire"
        self.components = []
        self.start_pt = None
        self.temp_line = None
        self.result = None

        self.setup_ui()

    # ---------------- بناء الواجهة ----------------
    def setup_ui(self):
        toolbar = tk.Frame(self.root, bg="#2b2b40", pady=10, padx=12)
        toolbar.pack(side=tk.TOP, fill=tk.X)

        tk.Button(
            toolbar, text="⚡ احسب الدائرة (MNA)", bg="#f59e0b", fg="black",
            font=("Tahoma", 10, "bold"), padx=16, pady=6, bd=0, cursor="hand2",
            command=self.solve_circuit
        ).pack(side=tk.LEFT, padx=5)

        tk.Button(
            toolbar, text="مسح الكل", bg="#ef4444", fg="white",
            font=("Tahoma", 10, "bold"), padx=14, pady=6, bd=0, cursor="hand2",
            command=self.clear_canvas
        ).pack(side=tk.RIGHT, padx=5)

        self.tool_btns = {}
        tools = [
            ("wire", "سلك توصيل"),
            ("resistor", "مقاومة (Ω)"),
            ("battery", "بطارية (V)"),
            ("switch", "مفتاح (Switch)"),
            ("ground", "أرضي (GND)"),
            ("unknown", "؟ مقاومة مجهولة"),
        ]
        for t_id, name in tools:
            btn = tk.Button(
                toolbar, text=name, bg="#3b82f6", fg="white",
                font=("Tahoma", 10, "bold"), padx=14, pady=6, bd=0, cursor="hand2",
                command=lambda t=t_id: self.select_tool(t)
            )
            btn.pack(side=tk.RIGHT, padx=5)
            self.tool_btns[t_id] = btn

        main_frame = tk.Frame(self.root, bg="#1e1e2e")
        main_frame.pack(fill=tk.BOTH, expand=True)

        sidebar = tk.Frame(main_frame, bg="#252538", width=330, padx=14, pady=14)
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        tk.Label(
            sidebar, text="لوحة التحليل والنتائج", bg="#252538", fg="#93c5fd",
            font=("Tahoma", 12, "bold")
        ).pack(anchor="e", pady=(0, 8))

        hint = (
            "• اسحب بالماوس بين نقطتين لرسم العنصر.\n"
            "• البطارية: الطرف الأول سالب والتاني موجب (+).\n"
            "• دبل كليك: تعديل القيمة أو فتح/قفل المفتاح.\n"
            "• كليك يمين: حذف العنصر.\n"
            "• ؟ مقاومة مجهولة: اختار الأداة، اضغط على المقاومة، وأدخل التيار المقاس.\n"
            "• لازم تحط أرضي (GND) في الدائرة.\n"
            "• التيار الموجب دايمًا من الطرف الأول للتاني (السهم بيبيّن الاتجاه الفعلي)."
        )
        tk.Label(
            sidebar, text=hint, bg="#252538", fg="#a1a1aa",
            font=("Tahoma", 9), justify=tk.RIGHT, wraplength=300
        ).pack(anchor="e", pady=(0, 12))

        self.results_box = tk.Text(
            sidebar, bg="#1e1e2e", fg="#e2e8f0", font=("Tahoma", 10),
            bd=0, padx=10, pady=10, wrap=tk.WORD
        )
        self.results_box.pack(fill=tk.BOTH, expand=True)
        self.set_report("ارسم الدائرة وهتتحسب تلقائيًا (أو اضغط 'احسب الدائرة').")

        self.canvas = tk.Canvas(main_frame, bg="#181825", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Configure>", lambda e: self.redraw())

        self.select_tool("wire")

    def select_tool(self, tool_name):
        self.tool = tool_name
        for k, btn in self.tool_btns.items():
            btn.configure(bg="#10b981" if k == tool_name else "#3b82f6")

    def snap(self, val):
        return int(round(val / GRID)) * GRID

    def set_report(self, text):
        self.results_box.configure(state=tk.NORMAL)
        self.results_box.delete("1.0", tk.END)
        self.results_box.insert(tk.END, text)
        self.results_box.configure(state=tk.DISABLED)

    def clear_canvas(self):
        self.components.clear()
        self.result = None
        self.set_report("تم مسح الدائرة.")
        self.redraw()

    # ---------------- التفاعل بالماوس ----------------
    def on_mouse_down(self, event):
        x, y = self.snap(event.x), self.snap(event.y)
        if self.tool == "unknown":
            self.find_unknown(event)
            return
        if self.tool == "ground":
            self.components.append({
                "type": "ground", "x1": x, "y1": y, "x2": x, "y2": y + GRID, "value": 0.0
            })
            self.solve_circuit()
            return
        self.start_pt = (x, y)

    def on_mouse_drag(self, event):
        if not self.start_pt:
            return
        x, y = self.snap(event.x), self.snap(event.y)
        if self.temp_line:
            self.canvas.delete(self.temp_line)
        sx, sy = self.start_pt
        self.temp_line = self.canvas.create_line(sx, sy, x, y, fill="#94a3b8", width=2, dash=(4, 4))

    def on_mouse_up(self, event):
        if not self.start_pt:
            return
        if self.temp_line:
            self.canvas.delete(self.temp_line)
            self.temp_line = None

        x2, y2 = self.snap(event.x), self.snap(event.y)
        x1, y1 = self.start_pt
        self.start_pt = None

        if (x1, y1) != (x2, y2):
            val = 10.0 if self.tool == "resistor" else (12.0 if self.tool == "battery" else 0.0)
            self.components.append({
                "type": self.tool, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "value": val, "closed": True, "current": None
            })
            self.solve_circuit()

    def _nearest(self, event, types=None, radius=22):
        best, best_d = None, radius
        for i, c in enumerate(self.components):
            if types and c["type"] not in types:
                continue
            d = dist_to_segment(event.x, event.y, c["x1"], c["y1"], c["x2"], c["y2"])
            if c["type"] != "wire":
                d -= 6  # الأولوية للعناصر على الأسلاك
            if d < best_d:
                best, best_d = i, d
        return best

    def on_double_click(self, event):
        i = self._nearest(event, types=("switch", "resistor", "battery"))
        if i is None:
            return
        c = self.components[i]
        if c["type"] == "switch":
            c["closed"] = not c["closed"]
            self.solve_circuit()
        else:
            is_r = c["type"] == "resistor"
            title = "قيمة المقاومة" if is_r else "جهد البطارية"
            label = "أدخل القيمة بالأوم (Ω):" if is_r else "أدخل الجهد بالفولت (V):"
            val = simpledialog.askfloat(title, label, initialvalue=c["value"],
                                        minvalue=0.001, maxvalue=1e6, parent=self.root)
            if val is not None:
                c["value"] = val
                self.solve_circuit()

    def find_unknown(self, event):
        i = self._nearest(event, types=("resistor",), radius=34)
        if i is None:
            self.set_report("اضغط على مقاومة عشان تحسب قيمتها المجهولة.")
            return
        c = self.components[i]
        cur = simpledialog.askfloat(
            "مقاومة مجهولة", "أدخل التيار المقاس بالأمبير (A):",
            minvalue=1e-9, maxvalue=1e6, parent=self.root)
        if cur is None:
            return
        is_batt = messagebox.askyesno(
            "نوع التيار",
            "التيار ده هو تيار البطارية الكلي؟\n\nنعم = تيار البطارية\nلا = التيار المار في المقاومة المجهولة نفسها",
            parent=self.root)
        r, err = solve_unknown_resistor(self.components, i, cur, "battery" if is_batt else "self")
        if err:
            self.set_report("⚠ " + err)
            return
        c["value"] = float(f"{r:.6g}")
        self.solve_circuit()
        head = f"🔍 المقاومة المجهولة = {fmt(r, 'Ω')}\n(اتحطت كقيمة للمقاومة، والدائرة اتحسبت بيها)\n\n"
        self.set_report(head + self.results_box.get("1.0", tk.END).strip())

    def on_right_click(self, event):
        i = self._nearest(event)
        if i is not None:
            self.components.pop(i)
            self.solve_circuit()

    # ---------------- الحل ----------------
    def solve_circuit(self):
        for c in self.components:
            c["current"] = None
            c["vdrop"] = None
        self.result = None

        if not self.components:
            self.set_report("مفيش دائرة لسه.")
            self.redraw()
            return

        res = solve_mna(self.components)
        self.result = res

        if res.get("error"):
            self.set_report("⚠ " + res["error"])
            self.redraw()
            return

        for i, e in res["elem"].items():
            self.components[i]["current"] = e["i"]
            self.components[i]["vdrop"] = e["v"]

        self.set_report(self.build_report(res))
        self.redraw()

    def build_report(self, res):
        lines = ["✔ تم حل الدائرة", ""]
        lines.append("جهد العقد (بالنسبة للأرضي):")
        for name, v in sorted(res["nodes"].items(), key=lambda kv: (kv[0] != "GND", kv[0])):
            lines.append(f"  {name}: {fmt(v, 'V')}")

        names = {"resistor": "مقاومة", "battery": "بطارية", "switch": "مفتاح"}
        counters = {"resistor": 0, "battery": 0, "switch": 0}
        p_supplied = p_consumed = 0.0
        lines += ["", "العناصر:"]
        for i, c in enumerate(self.components):
            t = c["type"]
            if t not in names:
                continue
            counters[t] += 1
            title = f"{names[t]} #{counters[t]}"
            if t == "resistor":
                title += f" ({c['value']:g} Ω)"
            elif t == "battery":
                title += f" ({c['value']:g} V)"
            else:
                title += " (مقفول)" if c.get("closed", True) else " (مفتوح)"
            e = res["elem"].get(i)
            if e is None:
                lines.append(f"{title}\n  مش متوصل بالأرضي")
                continue
            if t == "battery":
                p = c["value"] * e["i"]
                p_supplied += p
                lines.append(f"{title}\n  التيار: {fmt(e['i'], 'A')}   القدرة المُعطاة: {fmt(p, 'W')}")
            else:
                p = e["v"] * e["i"]
                if t == "resistor":
                    p_consumed += p
                lines.append(f"{title}\n  فرق الجهد: {fmt(abs(e['v']), 'V')}   التيار: {fmt(abs(e['i']), 'A')}"
                             + (f"   القدرة: {fmt(p, 'W')}" if t == "resistor" else ""))

        req = equivalent_resistances(self.components)
        if req:
            lines += ["", "المقاومة المكافئة (من طرفي البطارية):"]
            bn = 0
            for i, c in enumerate(self.components):
                if c["type"] != "battery":
                    continue
                bn += 1
                if i not in req:
                    continue
                r = req[i]
                txt = "∞ (دائرة مفتوحة)" if r is None or r > 1e8 else fmt(r, "Ω")
                lines.append(f"  بطارية #{bn}: {txt}")
            if sum(1 for c in self.components if c["type"] == "battery") > 1:
                lines.append("  (باقي البطاريات اتحسبت كقصر)")

        lines += ["", f"القدرة المُعطاة من البطاريات: {fmt(p_supplied, 'W')}",
                  f"القدرة المستهلكة في المقاومات: {fmt(p_consumed, 'W')}"]
        if res["warnings"]:
            lines += [""] + ["⚠ " + w for w in res["warnings"]]
        return "\n".join(lines)

    # ---------------- الرسم ----------------
    def redraw(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width() or 800
        h = self.canvas.winfo_height() or 650

        for x in range(0, w, GRID):
            for y in range(0, h, GRID):
                self.canvas.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill="#33334d", outline="")

        for c in self.components:
            self.draw_component(c)

        # نقاط التقاء (3 أطراف أو أكتر)
        counts = {}
        for c in self.components:
            pts = [(c["x1"], c["y1"])]
            if c["type"] != "ground":
                pts.append((c["x2"], c["y2"]))
            for p in pts:
                counts[p] = counts.get(p, 0) + 1
        for (px, py), n in counts.items():
            if n >= 3:
                self.canvas.create_oval(px - 6, py - 6, px + 6, py + 6, fill="#34d399", outline="")

        # جهد العقد
        if self.result and not self.result.get("error"):
            shown = set()
            for (px, py), name in self.result["point_name"].items():
                if name in shown or name == "GND":
                    continue
                shown.add(name)
                v = self.result["nodes"][name]
                self.canvas.create_text(px + 10, py - 12, text=f"{name}: {fmt(v, 'V')}",
                                        fill="#67e8f9", font=("Tahoma", 8, "bold"), anchor="w")

    def _arrow(self, c, color="#34d399"):
        cur = c.get("current")
        if cur is None or abs(cur) < 1e-9:
            return
        x1, y1, x2, y2 = c["x1"], c["y1"], c["x2"], c["y2"]
        L = math.hypot(x2 - x1, y2 - y1) or 1
        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        s = 1 if cur > 0 else -1
        ax, ay = x1 + (x2 - x1) * 0.8, y1 + (y2 - y1) * 0.8
        self.canvas.create_line(ax - s * dx * 7, ay - s * dy * 7, ax + s * dx * 7, ay + s * dy * 7,
                                fill=color, width=2, arrow=tk.LAST, arrowshape=(9, 11, 4))

    def draw_component(self, c):
        x1, y1, x2, y2 = c["x1"], c["y1"], c["x2"], c["y2"]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        L = math.hypot(x2 - x1, y2 - y1) or 1
        dx, dy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -dy, dx
        t = c["type"]
        cv = self.canvas

        if t == "wire":
            cv.create_line(x1, y1, x2, y2, fill="#60a5fa", width=3)

        elif t == "resistor":
            col = "#fbbf24"
            hl = min(22, L / 2 - 4)
            cv.create_line(x1, y1, mx - dx * hl, my - dy * hl, fill=col, width=3)
            cv.create_line(mx + dx * hl, my + dy * hl, x2, y2, fill=col, width=3)
            pts = [mx - dx * hl + nx * 10, my - dy * hl + ny * 10,
                   mx + dx * hl + nx * 10, my + dy * hl + ny * 10,
                   mx + dx * hl - nx * 10, my + dy * hl - ny * 10,
                   mx - dx * hl - nx * 10, my - dy * hl - ny * 10]
            cv.create_polygon(pts, fill="#1e1e2e", outline=col, width=2)
            cv.create_text(mx - nx * 24, my - ny * 24, text=f"{c['value']:g} Ω",
                           fill="#ffffff", font=("Tahoma", 9, "bold"))
            if c.get("current") is not None:
                cv.create_text(mx + nx * 26, my + ny * 26, text=fmt(abs(c["current"]), "A"),
                               fill="#34d399", font=("Tahoma", 9, "bold"))
                self._arrow(c)

        elif t == "battery":
            cv.create_line(x1, y1, x2, y2, fill="#f87171", width=3)
            cv.create_oval(mx - 15, my - 15, mx + 15, my + 15, fill="#ef4444", outline="white", width=1.5)
            cv.create_text(mx - dx * 7, my - dy * 7, text="−", fill="white", font=("Tahoma", 11, "bold"))
            cv.create_text(mx + dx * 7, my + dy * 7, text="+", fill="white", font=("Tahoma", 11, "bold"))
            cv.create_text(mx - nx * 26, my - ny * 26, text=f"{c['value']:g} V",
                           fill="#ffffff", font=("Tahoma", 9, "bold"))
            if c.get("current") is not None:
                cv.create_text(mx + nx * 28, my + ny * 28, text=fmt(abs(c["current"]), "A"),
                               fill="#34d399", font=("Tahoma", 9, "bold"))
                self._arrow(c)

        elif t == "switch":
            closed = c.get("closed", True)
            col = "#34d399" if closed else "#f43f5e"
            ax, ay = mx - dx * 14, my - dy * 14
            bx, by = mx + dx * 14, my + dy * 14
            cv.create_line(x1, y1, ax, ay, fill=col, width=3)
            cv.create_line(bx, by, x2, y2, fill=col, width=3)
            if closed:
                cv.create_line(ax, ay, bx, by, fill=col, width=3)
            else:
                cv.create_line(ax, ay, mx + dx * 8 - nx * 16, my + dy * 8 - ny * 16, fill=col, width=3)
            cv.create_text(mx - nx * 26, my - ny * 26, text="مغلق" if closed else "مفتوح",
                           fill="#e2e8f0", font=("Tahoma", 9, "bold"))
            if closed and c.get("current") is not None:
                cv.create_text(mx + nx * 26, my + ny * 26, text=fmt(abs(c["current"]), "A"),
                               fill="#34d399", font=("Tahoma", 9, "bold"))
                self._arrow(c)

        elif t == "ground":
            cv.create_line(x1, y1, x1, y1 + 20, fill="#9ca3af", width=3)
            cv.create_line(x1 - 14, y1 + 20, x1 + 14, y1 + 20, fill="#9ca3af", width=3)
            cv.create_line(x1 - 8, y1 + 26, x1 + 8, y1 + 26, fill="#9ca3af", width=3)

        cv.create_oval(x1 - 4, y1 - 4, x1 + 4, y1 + 4, fill="white", outline="")
        if t != "ground":
            cv.create_oval(x2 - 4, y2 - 4, x2 + 4, y2 + 4, fill="white", outline="")


def main():
    root = tk.Tk()
    CircuitSimulatorPro(root)
    root.mainloop()


if __name__ == "__main__":
    main()
