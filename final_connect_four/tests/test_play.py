"""Test phần logic của demo (không mở cửa sổ). Phụ trách: Nguyễn Trọng Phúc."""

from play import GameController, choose_mode, make_player, info_lines, winning_cells, chart_data
from utils.arena import random_agent, load_config
from utils import alphabeta
from conftest import set_seed


def test_nguoi_dau_may_dung_luot():
    set_seed(0)
    game = GameController(("Người chơi", None), ("Máy", random_agent))
    assert game.is_human_turn()
    # máy chưa tới lượt nên chưa có gì thay đổi; người đi cột 4
    row, col, color = game.human_move(4)
    assert (row, col, color) == (0, 4, "red")
    assert not game.is_human_turn()
    # người bấm thêm khi chưa tới lượt thì bị bỏ qua
    assert game.human_move(3) is None
    row, col, color = game.ai_move()
    assert color == "yellow"
    assert game.is_human_turn()


def test_nguoi_bam_cot_day_hoac_ngoai_ban():
    game = GameController(("Người 1", None), ("Người 2", None))
    for _ in range(6):
        game.human_move(1)
    assert 1 not in game.env.validinputs
    assert game.human_move(1) is None
    assert game.human_move(None) is None


def test_may_dau_may_den_het_van_va_thong_bao():
    set_seed(3)
    game = GameController(("Máy A", random_agent), ("Máy B", random_agent))
    while not game.env.done:
        game.ai_move()
    text = game.status_text()
    assert ("thắng" in text) or (text == "Hòa!")


def answers(choices, values):
    """Tạo hai hàm hỏi giả: trả lần lượt các lựa chọn và giá trị cho trước."""
    choices = list(choices)
    values = list(values)

    def ask_choice(title, options):
        return choices.pop(0)

    def ask_value(title, prompt, default, low, high):
        return values.pop(0)

    return ask_choice, ask_value


def test_mac_dinh_la_cau_hinh_giai_dau():
    cfg = load_config("config.yaml")
    text, spec, overrides = choose_mode(3, cfg)
    assert spec is cfg["agents"]["cap3"]
    assert overrides == {"prune": True, "depth": 3}
    text, spec, overrides = choose_mode(7, cfg)
    assert spec is cfg["agents"]["cap7"]
    assert overrides["num_simulations"] == 200
    assert overrides["c_puct"] == cfg["agents"]["cap7"]["params"]["c_puct"]


def test_cap3_minimax_thuan_va_che_do_thoi_gian():
    cfg = load_config("config.yaml")
    ask_choice, ask_value = answers([2, 1], [2])
    text, spec, overrides = choose_mode(3, cfg, ask_choice, ask_value)
    assert overrides == {"prune": False, "depth": 2}
    assert "Minimax thuần" in text
    ask_choice, ask_value = answers([1, 2], [0.3])
    text, spec, overrides = choose_mode(3, cfg, ask_choice, ask_value)
    assert overrides == {"prune": True, "time_limit": 0.3}


def test_cap3_cat_tia_xet_it_nut_hon():
    # cùng độ sâu, cùng thế cờ: Alpha-Beta phải xét ít nút hơn Minimax thuần
    cfg = load_config("config.yaml")
    nodes = {}
    for algo in (1, 2):
        ask_choice, ask_value = answers([algo, 1], [3])
        player = make_player(3, cfg, ask_choice, ask_value)
        game = GameController(player, ("Người", None))
        game.ai_move()
        nodes[algo] = alphabeta.LAST_INFO["nodes"]
        assert any("nút" in line for line in game.last_lines)
    assert nodes[1] < nodes[2]


def test_cap4_va_cap7_chon_ngan_sach():
    cfg = load_config("config.yaml")
    ask_choice, ask_value = answers([1], [50])
    text, spec, overrides = choose_mode(4, cfg, ask_choice, ask_value)
    assert overrides == {"num_simulations": 50}
    ask_choice, ask_value = answers([4, 2], [0.2])
    text, spec, overrides = choose_mode(7, cfg, ask_choice, ask_value)
    assert spec is cfg["rq3_ablation"]["mcts_thuan"]
    assert overrides["time_limit"] == 0.2
    assert "MCTS thuần" in text


def test_dong_thong_tin():
    lines = info_lines("red", 4, 0.123, {"simulations": 10, "visits": {3: 2, 4: 7}})
    assert lines[0].startswith("Đỏ đi cột 4")
    assert "Lượt thăm: 3: 2  4: 7" in lines


def test_tim_bon_quan_thang():
    game = GameController(("A", None), ("B", None))
    for col in [1, 7, 2, 7, 3, 7]:
        game.human_move(col)
    assert winning_cells(game.env) == []
    game.human_move(4)
    assert winning_cells(game.env) == [(1, 0), (2, 0), (3, 0), (4, 0)]


def test_bieu_do_chon_dung_so_lieu():
    assert chart_data({}) is None
    assert chart_data({"rule": "win"}) is None
    title, values, digits = chart_data({"nodes": 5, "depth": 3, "scores": {4: 0.01}})
    assert values == {4: 0.01} and digits == 3
    title, values, digits = chart_data({"simulations": 9, "visits": {1: 3}, "priors": {1: 1.0}})
    assert values == {1: 3} and digits == 0
