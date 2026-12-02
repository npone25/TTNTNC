"""Demo: người–máy và máy–máy, chọn cấp độ AI và chế độ chơi cho từng bên.

Kế thừa: ý tưởng giao diện bàn cờ (khung xanh, quân rơi từ trên xuống) trong conn_env.py và conn_manual trong
ch03util.py, repo markhliu/AlphaGoSimplified của sách AlphaGo Simplified (Mark Liu), giấy phép MIT; bản sao ở
tham_khao_sach/utils/.
Sửa: bản của sách vẽ bằng turtle và đóng cửa sổ sau mỗi ván; ở đây vẽ bằng tkinter (có sẵn trong Python),
chơi nhiều ván trong cùng một cửa sổ.
Thêm: bảng chọn người chơi và chế độ chơi cho từng bên; bấm chuột vào cột để đi, có quân xem trước khi rê chuột;
máy suy nghĩ ở luồng phụ nên cửa sổ không bị đơ; biểu đồ dưới bàn cờ cho thấy máy đã tính gì ở từng cột
(điểm Alpha-Beta, lượt thăm của cây, xác suất của mạng); tô sáng 4 quân thắng; chế độ chỉ in chữ (--text).
Phụ trách: Nguyễn Trọng Phúc.

Chế độ chơi của từng cấp (lựa chọn đầu tiên luôn là cấu hình dùng trong giải đấu):
    cấp 1, 2: không có tùy chọn
    cấp 3: Alpha-Beta hoặc Minimax thuần (không cắt tỉa); độ sâu cố định hoặc giới hạn thời gian (đào sâu dần)
    cấp 4: số mô phỏng cố định hoặc giới hạn thời gian
    cấp 5, 6: đi cột xác suất cao nhất hoặc rút ngẫu nhiên theo xác suất
    cấp 7: đầy đủ / chỉ mạng value / chỉ prior / MCTS thuần (bốn cấu hình ablation RQ3);
           số mô phỏng cố định hoặc giới hạn thời gian

Chạy (đứng trong thư mục final_connect_four):
    python play.py            # cửa sổ bàn cờ
    python play.py --text     # chỉ in bàn cờ dạng chữ, gõ số cột
Tham số mặc định của từng cấp lấy từ config.yaml (mục agents và rq3_ablation). Cấp 5-7 cần file mô hình trong files/.
"""

import sys
import time
import threading

from utils.conn_simple_env import conn
from utils.arena import load_config, build_agent

LEVEL_NAMES = {
    1: "cấp 1 – ngẫu nhiên",
    2: "cấp 2 – luật heuristic",
    3: "cấp 3 – Minimax/Alpha-Beta",
    4: "cấp 4 – MCTS/UCT",
    5: "cấp 5 – mạng policy",
    6: "cấp 6 – policy gradient",
    7: "cấp 7 – PUCT + mạng (AlphaGo)",
}

# Bốn cấu hình của cấp 7: (khóa trong config.yaml, tên ngắn, mô tả trong menu)
CAP7_VARIANTS = [
    ("day_du", "đầy đủ", "Đầy đủ: prior P + mạng value (như giải đấu)"),
    ("them_value", "chỉ value", "Chỉ mạng value, prior chia đều"),
    ("them_prior", "chỉ prior", "Chỉ prior P, lá chơi ngẫu nhiên đến hết ván"),
    ("mcts_thuan", "MCTS thuần", "MCTS thuần: không dùng mạng nào"),
]

# Tên các luật của cấp 2 (LAST_INFO["rule"] trong rules.py)
RULE_NAMES = {
    "one_move": "chỉ còn một cột",
    "win": "đi thắng ngay",
    "block": "chặn nước thắng của đối thủ",
    "center": "đi cột giữa",
    "look_ahead": "nhìn trước 3 nước",
    "random_safe": "ngẫu nhiên trong các cột an toàn",
}

COLOR_NAME = {"red": "Đỏ", "yellow": "Vàng"}


# Chọn chế độ chơi
# ask_choice(tiêu đề, danh sách lựa chọn) trả về số thứ tự 1, 2, ...
# ask_value(tiêu đề, lời nhắc, mặc định, nhỏ nhất, lớn nhất) trả về một số
# Cửa sổ và chế độ chữ truyền hai hàm hỏi của mình vào.

def default_choice(title, options):
    """Không hỏi: luôn lấy lựa chọn 1 (cấu hình giải đấu)."""
    return 1


def default_value(title, prompt, default, low, high):
    """Không hỏi: luôn lấy giá trị mặc định."""
    return default


def ask_budget(title, default_sims, ask_choice, ask_value):
    """Hỏi ngân sách của cấp 4 và cấp 7. Trả về (mô tả, tham số ghi đè)."""
    stop = ask_choice(title + " – ngân sách mỗi nước",
                      [f"Số mô phỏng cố định (giải đấu: {default_sims})",
                       "Giới hạn thời gian mỗi nước"])
    if stop == 1:
        sims = int(ask_value(title + " – số mô phỏng", "Số mô phỏng mỗi nước (10-5000)",
                             default_sims, 10, 5000))
        return (f"{sims} mô phỏng/nước", {"num_simulations": sims})
    seconds = ask_value(title + " – thời gian", "Số giây suy nghĩ mỗi nước (0.1-10)", 0.5, 0.1, 10)
    return (f"{seconds:g} giây/nước", {"time_limit": seconds})


def choose_mode(level, cfg, ask_choice=default_choice, ask_value=default_value):
    """Hỏi chế độ chơi của một cấp AI.

    Trả về (mô tả chế độ, mục cấu hình cho build_agent, tham số ghi đè).
    """
    spec = cfg["agents"][f"cap{level}"]
    params = spec.get("params") or {}

    if level in (1, 2):
        return ("", spec, {})

    if level == 3:
        algo = ask_choice("Cấp 3 – thuật toán",
                          ["Alpha-Beta, có cắt tỉa (như giải đấu)",
                           "Minimax thuần, không cắt tỉa"])
        prune = algo == 1
        if prune:
            algo_text = "Alpha-Beta"
        else:
            algo_text = "Minimax thuần"
        default_depth = params.get("depth", 3)
        stop = ask_choice("Cấp 3 – cách dừng tìm kiếm",
                          [f"Độ sâu cố định (giải đấu: {default_depth})",
                           "Giới hạn thời gian mỗi nước (đào sâu dần)"])
        if stop == 1:
            prompt = ("Số nước nhìn thêm sau nước của mình (1-6).\n"
                      "Minimax thuần từ độ sâu 5 trở lên có thể chờ khá lâu.")
            depth = int(ask_value("Cấp 3 – độ sâu", prompt, default_depth, 1, 6))
            return (f"{algo_text}, độ sâu {depth}", spec, {"prune": prune, "depth": depth})
        seconds = ask_value("Cấp 3 – thời gian", "Số giây suy nghĩ mỗi nước (0.1-10)", 0.5, 0.1, 10)
        return (f"{algo_text}, {seconds:g} giây/nước", spec, {"prune": prune, "time_limit": seconds})

    if level == 4:
        budget_text, overrides = ask_budget("Cấp 4", params.get("num_simulations", 400),
                                            ask_choice, ask_value)
        return (budget_text, spec, overrides)

    if level in (5, 6):
        pick = ask_choice(f"Cấp {level} – cách chọn nước",
                          ["Đi cột xác suất cao nhất (như giải đấu)",
                           "Rút ngẫu nhiên theo xác suất (mỗi ván một khác)"])
        if pick == 1:
            return ("chọn xác suất cao nhất", spec, {"sample": False})
        return ("rút theo xác suất", spec, {"sample": True})

    if level == 7:
        menu = []
        for key, short, text in CAP7_VARIANTS:
            menu.append(text)
        pick = ask_choice("Cấp 7 – thành phần sử dụng", menu)
        key, short, text = CAP7_VARIANTS[pick - 1]
        # cấu hình đầy đủ lấy đúng mục của giải đấu, ba cấu hình còn lại lấy từ ablation RQ3
        if key == "day_du":
            base = spec
        else:
            base = cfg["rq3_ablation"][key]
        budget_text, overrides = ask_budget("Cấp 7", params.get("num_simulations", 200),
                                            ask_choice, ask_value)
        # RQ3 chạy ablation với c_puct đã chọn ở nb5, nên dùng chung c_puct của cấp 7
        overrides["c_puct"] = params.get("c_puct", 0.5)
        return (f"{short}, {budget_text}", base, overrides)

    raise ValueError(f"Không có cấp {level}")


def make_player(level, cfg, ask_choice=default_choice, ask_value=default_value):
    """level 0 là người chơi, 1-7 là cấp AI.

    Trả về (tên, hàm chọn nước, hàm lấy thông tin, mô tả chế độ); người chơi có hàm chọn nước là None.
    """
    if level == 0:
        return ("Người chơi", None, None, "")
    mode_text, spec, overrides = choose_mode(level, cfg, ask_choice, ask_value)
    agent_fn, info_fn = build_agent(spec, overrides)
    return (LEVEL_NAMES[level], agent_fn, info_fn, mode_text)


def describe_player(player):
    """Tên kèm chế độ, ví dụ "cấp 3 – Minimax/Alpha-Beta: Alpha-Beta, độ sâu 3"."""
    if len(player) > 3 and player[3]:
        return f"{player[0]}: {player[3]}"
    return player[0]


# Máy đã nghĩ gì

def format_columns(values, digits):
    """{cột: số} thành chuỗi "1: 0.12  2: 0.30 ..." theo thứ tự cột."""
    parts = []
    for col in sorted(values):
        value = values[col]
        if digits == 0:
            parts.append(f"{col}: {value}")
        else:
            parts.append(f"{col}: {value:.{digits}f}")
    return "  ".join(parts)


def info_lines(color, col, seconds, info):
    """Các dòng mô tả nước máy vừa đi, đọc từ LAST_INFO của tác tử."""
    lines = [f"{COLOR_NAME[color]} đi cột {col} – nghĩ {seconds:.2f} giây"]
    if not info:
        return lines
    # cấp 2
    if "rule" in info:
        lines.append("Luật đã dùng: " + RULE_NAMES.get(info["rule"], info["rule"]))
    # cấp 3
    if "nodes" in info:
        if info["nodes"] == 0:
            lines.append("Có nước thắng ngay, không cần tìm kiếm")
        else:
            nodes = f"{info['nodes']:,}".replace(",", ".")
            lines.append(f"Đã xét {nodes} nút, độ sâu đạt được {info['depth']}")
        if "scores" in info:
            lines.append("Điểm từng cột: " + format_columns(info["scores"], 3))
    # cấp 4 và cấp 7
    if "simulations" in info:
        if info["simulations"] == 0:
            lines.append("Chỉ còn một cột, đi luôn")
        else:
            lines.append(f"Đã chạy {info['simulations']} mô phỏng")
        if "visits" in info:
            lines.append("Lượt thăm: " + format_columns(info["visits"], 0))
        if "priors" in info:
            lines.append("Prior P: " + format_columns(info["priors"], 2))
    # cấp 5 và cấp 6
    if "probs" in info:
        lines.append("Xác suất: " + format_columns(info["probs"], 2))
    return lines


def chart_data(info):
    """Số liệu để vẽ biểu đồ dưới bàn cờ: (tiêu đề, {cột: số}, số chữ số thập phân) hoặc None."""
    if not info:
        return None
    if "visits" in info and info["visits"]:
        return ("Lượt thăm của cây ở từng cột", info["visits"], 0)
    if "probs" in info:
        return ("Xác suất mạng cho từng cột", info["probs"], 2)
    if "scores" in info:
        return ("Điểm Alpha-Beta của từng cột (theo góc bên vừa đi)", info["scores"], 3)
    return None


def winning_cells(env):
    """Bốn ô (cột 1-7, hàng 0-5) tạo thành đường thắng; chưa có ai thắng thì trả về []."""
    state = env.state
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
    for col in range(7):
        for row in range(6):
            if state[col][row] == 0:
                continue
            for d_col, d_row in directions:
                cells = []
                for k in range(4):
                    c = col + k * d_col
                    r = row + k * d_row
                    if 0 <= c <= 6 and 0 <= r <= 5 and state[c][r] == state[col][row]:
                        cells.append((c + 1, r))
                if len(cells) == 4:
                    return cells
    return []


class GameController:
    """Phần logic của một ván demo, không phụ thuộc giao diện (để test được).

    Mỗi bên là một bộ (tên, hàm chọn nước) hoặc (tên, hàm chọn nước, hàm lấy thông tin, mô tả chế độ).
    """

    def __init__(self, red_player, yellow_player):
        self.players = {"red": red_player, "yellow": yellow_player}
        self.env = conn()
        self.moves = []
        self.last_info = {}
        self.last_lines = []

    def player_name(self, color):
        return self.players[color][0]

    def is_human_turn(self):
        return (not self.env.done) and self.players[self.env.turn][1] is None

    def human_move(self, col):
        """Người chơi đi cột col. Trả về (hàng, cột, màu) của quân vừa đặt, hoặc None nếu không hợp lệ."""
        if not self.is_human_turn():
            return None
        if col is None or col not in self.env.validinputs:
            return None
        move = self._apply(col)
        self.last_info = {}
        self.last_lines = [f"{COLOR_NAME[move[2]]} (người chơi) đi cột {col}"]
        return move

    def think(self):
        """Máy nghĩ nước đi nhưng chưa đi (chạy được ở luồng phụ). Trả về (cột, số giây, thông tin)."""
        player = self.players[self.env.turn]
        start = time.perf_counter()
        col = player[1](self.env.clone())
        seconds = time.perf_counter() - start
        # đọc thông tin ngay sau khi nghĩ, trước khi bên kia (có thể cùng module) ghi đè
        info = {}
        if len(player) > 2 and player[2] is not None:
            info = player[2]()
        return (col, seconds, info)

    def apply_ai(self, col, seconds, info):
        """Đi nước máy đã nghĩ. Trả về (hàng, cột, màu) của quân vừa đặt."""
        move = self._apply(col)
        self.last_info = info
        self.last_lines = info_lines(move[2], col, seconds, info)
        return move

    def ai_move(self):
        """Máy nghĩ rồi đi luôn một nước."""
        col, seconds, info = self.think()
        return self.apply_ai(col, seconds, info)

    def _apply(self, col):
        color = self.env.turn
        row = len(self.env.occupied[col - 1])
        self.env.step(col)
        self.moves.append(col)
        return (row, col, color)

    def players_lines(self):
        """Hai dòng ghi ai cầm quân nào, chơi chế độ gì."""
        return [f"Đỏ – {describe_player(self.players['red'])}",
                f"Vàng – {describe_player(self.players['yellow'])}"]

    def status_text(self):
        """Dòng trạng thái."""
        if self.env.done:
            winner = self.env.winner()
            if winner == "draw":
                return "Hòa!"
            return f"{COLOR_NAME[winner]} ({self.player_name(winner)}) thắng!"
        color = self.env.turn
        if self.is_human_turn():
            return f"Lượt {COLOR_NAME[color]}: bấm vào một cột để đi"
        return f"Lượt {COLOR_NAME[color]}: {self.player_name(color)} đang suy nghĩ..."


# Giao diện cửa sổ (tkinter)

FONT = "Segoe UI"
BG = "#0f172a"          # nền cửa sổ
PANEL = "#1e293b"       # nền khung bên phải
CARD = "#273449"        # nền thẻ người chơi
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
ACCENT = "#38bdf8"
BOARD = "#1d4ed8"
BOARD_EDGE = "#1e3a8a"
HOLE = "#0b1222"
BAR = "#475569"
DISC = {"red": ("#b91c1c", "#ef4444", "#fca5a5"),
        "yellow": ("#ca8a04", "#facc15", "#fef08a")}

CELL = 76               # cạnh một ô
RADIUS = 30             # bán kính quân
LEFT = 30               # lề trái của bàn trong khung vẽ
TOP = 86                # mép trên của bàn (phía trên để quân xem trước)
CHART_TOP = TOP + 6 * CELL + 34
CANVAS_W = 2 * LEFT + 7 * CELL
CANVAS_H = CHART_TOP + 128

LEVEL_CHOICES = ["Người chơi"] + [LEVEL_NAMES[i] for i in range(1, 8)]


def cell_center(col, row):
    """Tâm ô (cột 1-7, hàng 0-5 tính từ dưới lên) trên khung vẽ."""
    x = LEFT + (col - 0.5) * CELL
    y = TOP + (5 - row + 0.5) * CELL
    return (x, y)


def column_at(x):
    """Cột 1-7 ứng với tọa độ x trên khung vẽ, ngoài bàn thì None."""
    col = int((x - LEFT) // CELL) + 1
    if 1 <= col <= 7:
        return col
    return None


class PlayerPanel:
    """Thẻ chọn người chơi và chế độ cho một bên."""

    def __init__(self, parent, color, cfg, default_level, on_change):
        import tkinter as tk
        from tkinter import ttk
        self.tk = tk
        self.cfg = cfg
        self.on_change = on_change
        self.frame = tk.Frame(parent, bg=CARD, padx=14, pady=10)

        # tiêu đề: chấm màu + tên bên
        head = tk.Frame(self.frame, bg=CARD)
        head.pack(fill="x")
        dot = tk.Canvas(head, width=22, height=22, bg=CARD, highlightthickness=0)
        dot.create_oval(2, 2, 20, 20, fill=DISC[color][1], outline=DISC[color][0], width=2)
        dot.pack(side="left")
        if color == "red":
            title = "Đỏ – đi trước"
        else:
            title = "Vàng – đi sau"
        tk.Label(head, text=title, bg=CARD, fg=TEXT, font=(FONT, 12, "bold")).pack(side="left", padx=8)

        self.level_box = ttk.Combobox(self.frame, values=LEVEL_CHOICES, state="readonly", font=(FONT, 10))
        self.level_box.current(default_level)
        self.level_box.pack(fill="x", pady=(8, 2))
        self.level_box.bind("<<ComboboxSelected>>", self.level_changed)

        # các biến của menu chế độ
        self.algo = tk.IntVar(value=1)
        self.stop = tk.IntVar(value=1)
        self.pick = tk.IntVar(value=1)
        self.depth = tk.StringVar(value=str(self.param(3, "depth", 3)))
        self.sims = tk.StringVar(value="400")
        self.secs = tk.StringVar(value="0.5")

        # mỗi hàng là một khung con, hiện hay ẩn tùy cấp
        self.rows = {}
        self.rows["algo"] = self.radio_row("Thuật toán", self.algo, ["Alpha-Beta", "Minimax thuần"])
        variant_row = tk.Frame(self.frame, bg=CARD)
        tk.Label(variant_row, text="Thành phần", bg=CARD, fg=MUTED, font=(FONT, 9), width=11,
                 anchor="w").pack(side="left")
        names = []
        for key, short, text in CAP7_VARIANTS:
            names.append(text)
        self.variant_box = ttk.Combobox(variant_row, values=names, state="readonly", font=(FONT, 9))
        self.variant_box.current(0)
        self.variant_box.pack(side="left", fill="x", expand=True)
        self.rows["variant"] = variant_row
        self.rows["pick"] = self.radio_row("Chọn nước", self.pick, ["Xác suất cao nhất", "Rút ngẫu nhiên"])
        self.rows["stop"] = self.radio_row("Dừng theo", self.stop, ["Độ sâu", "Thời gian"])
        self.rows["depth"] = self.spin_row("Độ sâu (1-6)", self.depth, 1, 6, 1)
        self.rows["sims"] = self.spin_row("Số mô phỏng mỗi nước (10-5000)", self.sims, 10, 5000, 50)
        self.rows["secs"] = self.spin_row("Số giây mỗi nước (0,1-10)", self.secs, 0.1, 10, 0.1)
        self.refresh()

    def param(self, level, name, default):
        """Tham số giải đấu của một cấp trong config.yaml."""
        params = self.cfg["agents"][f"cap{level}"].get("params") or {}
        return params.get(name, default)

    def radio_row(self, label, variable, texts):
        tk = self.tk
        row = tk.Frame(self.frame, bg=CARD)
        tk.Label(row, text=label, bg=CARD, fg=MUTED, font=(FONT, 9), width=11, anchor="w").pack(side="left")
        buttons = []
        for i, text in enumerate(texts, start=1):
            button = tk.Radiobutton(row, text=text, variable=variable, value=i, command=self.refresh,
                                    bg=CARD, fg=TEXT, selectcolor=PANEL, activebackground=CARD,
                                    activeforeground=TEXT, font=(FONT, 10), highlightthickness=0, bd=0)
            button.pack(side="left", padx=(0, 8))
            buttons.append(button)
        row.buttons = buttons
        return row

    def spin_row(self, label, variable, low, high, step):
        tk = self.tk
        row = tk.Frame(self.frame, bg=CARD)
        tk.Label(row, text=label, bg=CARD, fg=MUTED, font=(FONT, 9)).pack(side="left")
        spin = tk.Spinbox(row, from_=low, to=high, increment=step, textvariable=variable, width=7,
                          font=(FONT, 10), bg=PANEL, fg=TEXT, buttonbackground=CARD,
                          insertbackground=TEXT, relief="flat", justify="center")
        spin.pack(side="right")
        return row

    def level(self):
        return self.level_box.current()

    def level_changed(self, event=None):
        level = self.level()
        # đổi cấp thì đưa các ô về cấu hình giải đấu của cấp đó
        self.algo.set(1)
        self.stop.set(1)
        self.pick.set(1)
        self.variant_box.current(0)
        if level == 4:
            self.sims.set(str(self.param(4, "num_simulations", 400)))
        if level == 7:
            self.sims.set(str(self.param(7, "num_simulations", 200)))
        self.refresh()
        self.on_change()

    def refresh(self):
        """Chỉ hiện các hàng dùng được cho cấp đang chọn."""
        level = self.level()
        stop_buttons = self.rows["stop"].buttons
        if level == 3:
            stop_buttons[0].config(text="Độ sâu")
            shown = ["algo", "stop"]
            if self.stop.get() == 1:
                shown.append("depth")
            else:
                shown.append("secs")
        elif level in (4, 7):
            stop_buttons[0].config(text="Số mô phỏng")
            shown = ["stop"]
            if level == 7:
                shown = ["variant", "stop"]
            if self.stop.get() == 1:
                shown.append("sims")
            else:
                shown.append("secs")
        elif level in (5, 6):
            shown = ["pick"]
        else:
            shown = []
        for name, row in self.rows.items():
            row.pack_forget()
        for name in shown:
            self.rows[name].pack(fill="x", pady=(5, 0))

    def answers(self):
        """Đổi lựa chọn trên thẻ thành hai hàm hỏi cho choose_mode."""
        choices = {
            "thuật toán": self.algo.get(),
            "cách dừng tìm kiếm": self.stop.get(),
            "ngân sách mỗi nước": self.stop.get(),
            "cách chọn nước": self.pick.get(),
            "thành phần sử dụng": self.variant_box.current() + 1,
        }
        values = {"độ sâu": self.depth.get(), "số mô phỏng": self.sims.get(), "thời gian": self.secs.get()}

        def ask_choice(title, options):
            key = title.split("– ")[-1]
            return choices.get(key, 1)

        def ask_value(title, prompt, default, low, high):
            key = title.split("– ")[-1]
            try:
                value = float(str(values.get(key, "")).replace(",", "."))
            except ValueError:
                return default
            return min(max(value, low), high)

        return ask_choice, ask_value


class App:
    """Cửa sổ demo: bàn cờ bên trái, bảng điều khiển bên phải."""

    def __init__(self, cfg):
        import tkinter as tk
        from tkinter import ttk, messagebox
        self.tk = tk
        self.messagebox = messagebox
        self.cfg = cfg
        self.controller = None
        self.game_id = 0          # tăng mỗi ván mới, để bỏ kết quả của luồng nghĩ thuộc ván cũ
        self.busy = False         # đang có quân rơi hoặc máy đang nghĩ
        self.player_cache = {}

        self.root = tk.Tk()
        self.root.title("Connect Four 7×6 – Game AI đa cấp độ – Nhóm 6")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=PANEL, background=CARD, foreground=TEXT,
                        arrowcolor=TEXT, bordercolor=CARD, lightcolor=CARD, darkcolor=CARD)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", TEXT)])
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 10))

        # bên trái: khung vẽ bàn cờ và biểu đồ
        left = tk.Frame(self.root, bg=BG, padx=16, pady=16)
        left.pack(side="left", fill="y")
        self.canvas = tk.Canvas(left, width=CANVAS_W, height=CANVAS_H, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", self.on_leave)
        self.canvas.bind("<Button-1>", self.on_click)

        # bên phải: bảng điều khiển
        right = tk.Frame(self.root, bg=PANEL, padx=18, pady=16, width=420)
        right.pack(side="right", fill="both")
        right.pack_propagate(False)
        tk.Label(right, text="Connect Four 7×6", bg=PANEL, fg=TEXT,
                 font=(FONT, 18, "bold")).pack(anchor="w")
        tk.Label(right, text="Game AI đa cấp độ · Nhóm 6 · TTNTNC", bg=PANEL, fg=MUTED,
                 font=(FONT, 10)).pack(anchor="w", pady=(0, 10))

        self.panels = {}
        self.panels["red"] = PlayerPanel(right, "red", cfg, 0, self.mark_settings_changed)
        self.panels["red"].frame.pack(fill="x")
        self.panels["yellow"] = PlayerPanel(right, "yellow", cfg, 3, self.mark_settings_changed)
        self.panels["yellow"].frame.pack(fill="x", pady=(10, 0))

        buttons = tk.Frame(right, bg=PANEL)
        buttons.pack(fill="x", pady=(12, 0))
        self.new_button = tk.Button(buttons, text="▶  Ván mới", command=self.new_game, bg=ACCENT, fg=BG,
                                    activebackground="#7dd3fc", activeforeground=BG, relief="flat",
                                    font=(FONT, 11, "bold"), padx=14, pady=6, cursor="hand2")
        self.new_button.pack(side="left")
        speed = tk.Frame(buttons, bg=PANEL)
        speed.pack(side="right")
        tk.Label(speed, text="Chờ giữa các nước máy (ms)", bg=PANEL, fg=MUTED, font=(FONT, 8)).pack()
        self.delay = tk.Scale(speed, from_=0, to=2000, resolution=100, orient="horizontal", length=150,
                              bg=PANEL, fg=TEXT, troughcolor=CARD, highlightthickness=0, bd=0,
                              font=(FONT, 8), activebackground=ACCENT)
        self.delay.set(500)
        self.delay.pack()

        self.status = tk.Label(right, text="Chọn người chơi cho hai bên rồi bấm Ván mới", bg=PANEL,
                               fg=ACCENT, font=(FONT, 12, "bold"), wraplength=380, justify="left")
        self.status.pack(anchor="w", pady=(10, 6))

        tk.Label(right, text="NƯỚC VỪA ĐI", bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")).pack(anchor="w")
        self.info = tk.Label(right, text="", bg=PANEL, fg=TEXT, font=(FONT, 10), wraplength=380,
                             justify="left")
        self.info.pack(anchor="w", pady=(2, 6))
        tk.Label(right, text="CÁC NƯỚC ĐÃ ĐI", bg=PANEL, fg=MUTED, font=(FONT, 8, "bold")).pack(anchor="w")
        self.history = tk.Label(right, text="–", bg=PANEL, fg=TEXT, font=(FONT, 10), wraplength=380,
                                justify="left")
        self.history.pack(anchor="w")

        self.draw_board()
        self.draw_chart(None, None)

    # vẽ

    def draw_board(self):
        """Vẽ lại toàn bộ: khung bàn, lỗ, quân theo thế cờ hiện tại, đánh dấu nước cuối và đường thắng."""
        c = self.canvas
        c.delete("board", "disc", "mark")
        x0 = LEFT - 10
        y0 = TOP - 10
        x1 = LEFT + 7 * CELL + 10
        y1 = TOP + 6 * CELL + 10
        c.create_rectangle(x0 + 4, y0 + 6, x1 + 4, y1 + 6, fill="#020617", outline="", tags="board")
        c.create_rectangle(x0, y0, x1, y1, fill=BOARD, outline=BOARD_EDGE, width=4, tags="board")
        for col in range(1, 8):
            for row in range(6):
                x, y = cell_center(col, row)
                c.create_oval(x - RADIUS - 2, y - RADIUS - 2, x + RADIUS + 2, y + RADIUS + 2,
                              fill=HOLE, outline=BOARD_EDGE, width=2, tags="board")
        if self.controller is None:
            return
        env = self.controller.env
        for col in range(1, 8):
            for row, color in enumerate(env.occupied[col - 1]):
                x, y = cell_center(col, row)
                self.draw_disc(x, y, color, "disc")
        # chấm trắng trên quân vừa đi
        if self.controller.moves:
            col = self.controller.moves[-1]
            row = len(env.occupied[col - 1]) - 1
            x, y = cell_center(col, row)
            c.create_oval(x - 6, y - 6, x + 6, y + 6, fill="white", outline="", tags="mark")
        # viền sáng quanh 4 quân thắng và đường nối
        cells = winning_cells(env)
        if cells:
            for col, row in cells:
                x, y = cell_center(col, row)
                c.create_oval(x - RADIUS - 4, y - RADIUS - 4, x + RADIUS + 4, y + RADIUS + 4,
                              outline="white", width=4, tags="mark")
            xa, ya = cell_center(cells[0][0], cells[0][1])
            xb, yb = cell_center(cells[-1][0], cells[-1][1])
            c.create_line(xa, ya, xb, yb, fill="white", width=6, capstyle="round", tags="mark")

    def draw_disc(self, x, y, color, tag):
        """Một quân có bóng: vòng ngoài tối, thân sáng, đốm sáng nhỏ phía trên trái."""
        dark, main, light = DISC[color]
        c = self.canvas
        c.create_oval(x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS, fill=dark, outline="", tags=tag)
        c.create_oval(x - RADIUS + 4, y - RADIUS + 4, x + RADIUS - 4, y + RADIUS - 4,
                      fill=main, outline="", tags=tag)
        c.create_oval(x - RADIUS + 11, y - RADIUS + 9, x - 4, y - 8, fill=light, outline="", tags=tag)

    def draw_chart(self, info, chosen):
        """Biểu đồ cột thẳng hàng với 7 cột của bàn cờ: máy đã tính gì ở từng cột."""
        c = self.canvas
        c.delete("chart")
        base = CHART_TOP + 98
        # trục ngang và số cột, thẳng hàng với cột của bàn cờ
        c.create_line(LEFT, base, LEFT + 7 * CELL, base, fill=BAR, tags="chart")
        for col in range(1, 8):
            x, y = cell_center(col, 0)
            c.create_text(x, base + 14, text=str(col), fill=MUTED, font=(FONT, 11, "bold"), tags="chart")
        data = chart_data(info)
        if data is None:
            c.create_text(LEFT, CHART_TOP, anchor="nw", fill=MUTED, font=(FONT, 10), tags="chart",
                          text="Biểu đồ: máy đã tính gì ở từng cột (hiện sau mỗi nước của cấp 3–7)")
            return
        title, values, digits = data
        c.create_text(LEFT, CHART_TOP, anchor="nw", text=title, fill=MUTED, font=(FONT, 10), tags="chart")
        numbers = list(values.values())
        low = min(numbers)
        high = max(numbers)
        # điểm Alpha-Beta có thể âm nên vẽ theo vị trí giữa nhỏ nhất và lớn nhất; lượt thăm, xác suất tính từ 0
        if digits != 3:
            low = 0
        for col in range(1, 8):
            x, y = cell_center(col, 0)
            if col not in values:
                c.create_text(x, base - 6, text="đầy", fill=BAR, font=(FONT, 9), tags="chart")
                continue
            value = values[col]
            if high > low:
                height = 6 + 58 * (value - low) / (high - low)
            else:
                height = 34
            fill = BAR
            if col == chosen:
                fill = ACCENT
            c.create_rectangle(x - 18, base - height, x + 18, base, fill=fill, outline="", tags="chart")
            if digits == 0:
                text = str(value)
            else:
                text = f"{value:.{digits}f}"
            c.create_text(x, base - height - 10, text=text, fill=TEXT, font=(FONT, 9), tags="chart")

    # điều khiển ván

    def mark_settings_changed(self):
        if self.controller is None or self.controller.env.done:
            self.set_status("Bấm Ván mới để chơi với lựa chọn mới", ACCENT)

    def set_status(self, text, color=ACCENT):
        self.status.config(text=text, fg=color)

    def build_player(self, color):
        """Tạo người chơi theo thẻ của một bên; nạp lại mô hình chỉ khi đổi cấu hình."""
        panel = self.panels[color]
        level = panel.level()
        if level == 0:
            return make_player(0, self.cfg)
        ask_choice, ask_value = panel.answers()
        mode_text, spec, overrides = choose_mode(level, self.cfg, ask_choice, ask_value)
        key = (level, mode_text)
        if key not in self.player_cache:
            agent_fn, info_fn = build_agent(spec, overrides)
            self.player_cache[key] = (LEVEL_NAMES[level], agent_fn, info_fn, mode_text)
        return self.player_cache[key]

    def new_game(self):
        self.set_status("Đang chuẩn bị người chơi (cấp 5–7 cần nạp mô hình)...", MUTED)
        self.root.update()
        try:
            red = self.build_player("red")
            yellow = self.build_player("yellow")
        except Exception as error:
            self.messagebox.showerror("Không tạo được người chơi", str(error))
            self.set_status("Chọn lại người chơi rồi bấm Ván mới", "#f87171")
            return
        self.game_id += 1
        self.busy = False
        self.controller = GameController(red, yellow)
        self.draw_board()
        self.draw_chart(None, None)
        self.info.config(text="\n".join(self.controller.players_lines()))
        self.history.config(text="–")
        self.root.after(200, self.next_turn)

    def next_turn(self):
        controller = self.controller
        moves = []
        for col in controller.moves:
            moves.append(str(col))
        self.history.config(text=" ".join(moves) or "–")
        if controller.env.done:
            winner = controller.env.winner()
            if winner == "draw":
                self.set_status("Hòa! Bấm Ván mới để chơi tiếp", TEXT)
            else:
                self.set_status(controller.status_text() + "  Bấm Ván mới để chơi tiếp", DISC[winner][2])
            return
        color = controller.env.turn
        self.set_status(controller.status_text(), DISC[color][2])
        if controller.is_human_turn():
            return
        # máy nghĩ ở luồng phụ, cửa sổ vẫn phản hồi; kết quả đọc lại bằng after()
        self.busy = True
        game_id = self.game_id
        result = {}

        def work():
            try:
                result["move"] = controller.think()
            except Exception as error:
                result["error"] = error

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.wait_for_thinking(thread, result, game_id)

    def wait_for_thinking(self, thread, result, game_id):
        if thread.is_alive():
            self.root.after(40, self.wait_for_thinking, thread, result, game_id)
            return
        if game_id != self.game_id:
            return
        if "error" in result:
            self.busy = False
            self.messagebox.showerror("Lỗi khi máy nghĩ", str(result["error"]))
            return
        col, seconds, info = result["move"]
        row, col, color = self.controller.apply_ai(col, seconds, info)
        self.info.config(text="\n".join(self.controller.last_lines))
        self.draw_chart(info, col)
        self.animate_drop(row, col, color, game_id, self.after_ai_move)

    def after_ai_move(self):
        self.root.after(int(self.delay.get()), self.next_turn)

    def animate_drop(self, row, col, color, game_id, on_done):
        """Quân rơi từ trên bàn xuống ô (hàng, cột), rơi nhanh dần."""
        self.busy = True
        self.canvas.delete("preview")
        x, target_y = cell_center(col, row)
        state = {"y": TOP - CELL / 2, "speed": 6}

        def step():
            if game_id != self.game_id:
                return
            self.canvas.delete("falling")
            state["y"] = min(state["y"] + state["speed"], target_y)
            state["speed"] += 3
            if state["y"] < target_y:
                self.draw_disc(x, state["y"], color, "falling")
                self.root.after(15, step)
                return
            self.draw_board()
            self.busy = False
            on_done()

        step()

    # chuột

    def on_motion(self, event):
        self.canvas.delete("preview")
        if self.controller is None or self.busy or not self.controller.is_human_turn():
            return
        col = column_at(event.x)
        if col is None or col not in self.controller.env.validinputs:
            return
        x, y = cell_center(col, 5)
        self.draw_disc(x, TOP - CELL / 2 - 2, self.controller.env.turn, "preview")

    def on_leave(self, event):
        self.canvas.delete("preview")

    def on_click(self, event):
        if self.controller is None or self.busy or not self.controller.is_human_turn():
            return
        move = self.controller.human_move(column_at(event.x))
        if move is None:
            self.set_status("Cột này đã đầy hoặc nằm ngoài bàn, chọn cột khác", "#f87171")
            return
        row, col, color = move
        self.info.config(text="\n".join(self.controller.last_lines))
        self.animate_drop(row, col, color, self.game_id, self.next_turn)

    def run(self):
        self.root.mainloop()


# Chế độ chữ (khi máy không mở được cửa sổ)

def ask_number(prompt, allowed):
    """Hỏi đến khi người dùng nhập một số nằm trong allowed."""
    while True:
        text = input(prompt).strip()
        try:
            number = int(text)
        except ValueError:
            print("Hãy nhập một số.")
            continue
        if number in allowed:
            return number
        print(f"Chỉ nhận các giá trị: {sorted(allowed)}")


def ask_choice_text(title, options):
    """Menu chữ; bấm Enter thì lấy mục 1."""
    print(f"\n{title}:")
    for i, text in enumerate(options, start=1):
        print(f"  {i}. {text}")
    while True:
        text = input("Lựa chọn (Enter = 1): ").strip()
        if text == "":
            return 1
        if text.isdigit() and 1 <= int(text) <= len(options):
            return int(text)
        print(f"Hãy nhập một số từ 1 đến {len(options)}.")


def ask_value_text(title, prompt, default, low, high):
    """Nhập một số; bấm Enter thì lấy giá trị mặc định."""
    print(f"\n{title}: {prompt}")
    while True:
        text = input(f"Giá trị (Enter = {default}): ").strip().replace(",", ".")
        if text == "":
            return default
        try:
            value = float(text)
        except ValueError:
            print("Hãy nhập một số.")
            continue
        if low <= value <= high:
            return value
        print(f"Chỉ nhận giá trị từ {low} đến {high}.")


def choose_player_text(color, cfg):
    print(f"\nChọn cho bên {COLOR_NAME[color]}:")
    print("  0. Người chơi")
    for level, name in LEVEL_NAMES.items():
        print(f"  {level}. {name}")
    while True:
        level = ask_number("Lựa chọn: ", [0, 1, 2, 3, 4, 5, 6, 7])
        try:
            return make_player(level, cfg, ask_choice_text, ask_value_text)
        except Exception as error:
            print(f"Chưa dùng được {LEVEL_NAMES[level]}: {error}")
            print("Hãy chọn cấp khác.")


def play_text_game(cfg):
    controller = GameController(choose_player_text("red", cfg), choose_player_text("yellow", cfg))
    print()
    for line in controller.players_lines():
        print(line)
    print("\n" + controller.env.render())
    while not controller.env.done:
        color = controller.env.turn
        if controller.is_human_turn():
            while True:
                col = ask_number(f"Lượt {COLOR_NAME[color]}, nhập cột (1-7): ", [1, 2, 3, 4, 5, 6, 7])
                if controller.human_move(col) is not None:
                    break
                print("Cột này đã đầy, chọn cột khác.")
        else:
            controller.ai_move()
            print()
            for line in controller.last_lines:
                print(line)
        print(controller.env.render())
    print("\n" + controller.status_text())


def main():
    cfg = load_config("config.yaml")
    if "--text" in sys.argv:
        while True:
            play_text_game(cfg)
            if input("\nChơi ván nữa? (c/k): ").strip().lower() != "c":
                break
        return
    try:
        app = App(cfg)
    except Exception as error:
        print(f"Không mở được cửa sổ ({error}). Hãy chạy: python play.py --text")
        return
    app.run()


if __name__ == "__main__":
    main()
