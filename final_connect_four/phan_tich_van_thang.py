# Phân tích ván thắng trong giải vòng tròn (nb6): cột giữa, hướng thắng, thế đôi, nước mở đầu
# Cách chạy (ở thư mục final_connect_four): python phan_tich_van_thang.py
# Kết quả: results/tables/nb8_phan_tich_van_thang.json (số liệu của mục 4.8 trong báo cáo)
import json
from collections import Counter, defaultdict

from utils.conn_simple_env import conn

LOG = "results/logs/nb6_giai_dau.jsonl"
RA = "results/tables/nb8_phan_tich_van_thang.json"
HUONG = {(1, 0): "ngang", (0, 1): "dọc", (1, 1): "chéo /", (1, -1): "chéo \\"}


def dung_ban(nuoc):
    # bàn dạng dict {(cot, hang): mau}, cột 1..7, hàng 0 là đáy
    ban = {}
    cao = [0] * 8
    for i, c in enumerate(nuoc):
        ban[(c, cao[c])] = "red" if i % 2 == 0 else "yellow"
        cao[c] += 1
    return ban, cao


def duong_thang(ban, o_cuoi):
    # tìm đường 4 quân đi qua quân cuối cùng
    mau = ban[o_cuoi]
    c0, r0 = o_cuoi
    for (dc, dr), ten in HUONG.items():
        cac_o = [(c0, r0)]
        c, r = c0 + dc, r0 + dr
        while ban.get((c, r)) == mau:
            cac_o.append((c, r))
            c, r = c + dc, r + dr
        c, r = c0 - dc, r0 - dr
        while ban.get((c, r)) == mau:
            cac_o.insert(0, (c, r))
            c, r = c - dc, r - dr
        if len(cac_o) >= 4:
            return ten, cac_o
    return None, []


def so_nuoc_thang_ngay(env, mau):
    # số cột mà bên mau thả vào là thắng ngay
    dem = 0
    for col in env.validinputs:
        thu = env.clone()
        thu.turn = mau
        thu.step(col)
        if thu.done and thu.reward != 0:
            dem += 1
    return dem


van = [json.loads(d) for d in open(LOG, encoding="utf-8")]
ket_qua = {"so_van": len(van)}

heat = Counter()
huong_theo_cap = defaultdict(Counter)
qua_cot4_theo_cap = defaultdict(lambda: [0, 0])
the_doi_theo_cap = defaultdict(lambda: [0, 0])
vi_du_the_doi = []
diem_theo_chenh = defaultdict(lambda: [0.0, 0])
mo_dau = defaultdict(lambda: [0.0, 0])
quan_cot4_thang_thua = [0, 0, 0]

for v in van:
    nuoc = v["moves"]
    # nước mở đầu đầu tiên (ngẫu nhiên) và điểm của bên Đỏ
    diem_do = 1.0 if v["winner"] == "red" else (0.5 if v["winner"] == "draw" else 0.0)
    mo_dau[nuoc[0]][0] += diem_do
    mo_dau[nuoc[0]][1] += 1
    # chênh lệch số quân ở cột 4 sau 12 nước (6 nước mỗi bên)
    if len(nuoc) > 12:
        ban12, _ = dung_ban(nuoc[:12])
        chenh = sum(1 for (c, r), m in ban12.items() if c == 4 and m == "red") - \
                sum(1 for (c, r), m in ban12.items() if c == 4 and m == "yellow")
        chenh = max(-2, min(2, chenh))
        diem_theo_chenh[chenh][0] += diem_do
        diem_theo_chenh[chenh][1] += 1
    if v["winner"] not in ("red", "yellow"):
        continue
    ban, cao = dung_ban(nuoc)
    c_cuoi = nuoc[-1]
    o_cuoi = (c_cuoi, cao[c_cuoi] - 1)
    ten, cac_o = duong_thang(ban, o_cuoi)
    cap = v[v["winner"]]
    for o in cac_o:
        heat[o] += 1
    huong_theo_cap[cap][ten] += 1
    huong_theo_cap["tat_ca"][ten] += 1
    qua4 = any(c == 4 for c, r in cac_o)
    for k in (cap, "tat_ca"):
        qua_cot4_theo_cap[k][0] += int(qua4)
        qua_cot4_theo_cap[k][1] += 1
    # số quân ở cột 4 của bên thắng và bên thua tại thế cuối
    ben_thua = "yellow" if v["winner"] == "red" else "red"
    quan_cot4_thang_thua[0] += sum(1 for (c, r), m in ban.items() if c == 4 and m == v["winner"])
    quan_cot4_thang_thua[1] += sum(1 for (c, r), m in ban.items() if c == 4 and m == ben_thua)
    quan_cot4_thang_thua[2] += 1
    # thế đôi: sau một nước của bên thắng, bên thắng có từ 2 nước thắng ngay
    # mà bên kia không có nước thắng ngay
    env = conn()
    co_the_doi = False
    for i, col in enumerate(nuoc[:-1]):
        env.step(col)
        nguoi_vua_di = "red" if i % 2 == 0 else "yellow"
        if nguoi_vua_di != v["winner"] or i < 2:
            continue
        if so_nuoc_thang_ngay(env, v["winner"]) >= 2 and so_nuoc_thang_ngay(env, ben_thua) == 0:
            co_the_doi = True
            if len(vi_du_the_doi) < 200:
                vi_du_the_doi.append({"cap_thang": cap, "doi_thu": v[ben_thua], "moves": nuoc[:i + 1],
                                      "ca_van": nuoc, "winner": v["winner"]})
            break
    for k in (cap, "tat_ca"):
        the_doi_theo_cap[k][0] += int(co_the_doi)
        the_doi_theo_cap[k][1] += 1

ket_qua["heat"] = {f"{c},{r}": n for (c, r), n in heat.items()}
ket_qua["huong"] = {k: dict(v) for k, v in huong_theo_cap.items()}
ket_qua["qua_cot4"] = {k: v for k, v in qua_cot4_theo_cap.items()}
ket_qua["the_doi"] = {k: v for k, v in the_doi_theo_cap.items()}
ket_qua["chenh_cot4_sau12"] = {str(k): v for k, v in sorted(diem_theo_chenh.items())}
ket_qua["mo_dau"] = {str(k): v for k, v in sorted(mo_dau.items())}
ket_qua["quan_cot4_thang_thua"] = quan_cot4_thang_thua
ket_qua["vi_du_the_doi"] = vi_du_the_doi
json.dump(ket_qua, open(RA, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("số ván", len(van))
print("qua cột 4", {k: (v[0], v[1], round(v[0] / v[1], 3)) for k, v in qua_cot4_theo_cap.items()})
print("hướng tất cả", dict(huong_theo_cap["tat_ca"]))
print("thế đôi", {k: (v[0], v[1], round(v[0] / v[1], 3)) for k, v in the_doi_theo_cap.items()})
print("chênh cột 4 sau 12 nước -> score Đỏ", {k: (round(v[0] / v[1], 3), v[1]) for k, v in sorted(diem_theo_chenh.items())})
print("nước mở đầu -> score Đỏ", {k: (round(v[0] / v[1], 3), v[1]) for k, v in sorted(mo_dau.items())})
print("quân cột 4 thắng/thua (trung bình)", quan_cot4_thang_thua[0] / quan_cot4_thang_thua[2], quan_cot4_thang_thua[1] / quan_cot4_thang_thua[2])
