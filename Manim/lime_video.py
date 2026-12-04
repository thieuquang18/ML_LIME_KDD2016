"""Video Manim minh họa LIME (6 phút 38 giây).

Chạy: manim -qh --resolution 1920,1080 --fps 30 Manim/lime_video.py LIMEExplained
Nguồn nội dung: Ribeiro, Singh, Guestrin (KDD 2016), DOI 10.1145/2939672.2939778.
Lưu ý: video không tự có tiếng; ghép giọng đọc bằng ffmpeg theo README.
"""
from manim import (
    Arrow, Circle, Create, Dot, DOWN, FadeIn, FadeOut,
    LEFT, Line, ORIGIN, Rectangle, RIGHT,
    RoundedRectangle, Scene, Text, UP, UR, VGroup, config, LaggedStart, Indicate,
)
import numpy as np
import csv, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "Source/results"

config.background_color = '#0c1828'
MAIN = '#eaf3fa'
DIM = '#93afc4'
TEAL = '#4bd3c1'
GOLD = '#f6c86a'
RED = '#f28e86'
BLUE = '#80a7ec'
FONT = 'DejaVu Sans'


def pt(x: float, y: float, z: float = 0.0) -> tuple[float, float, float]:
    return (float(x), float(y), float(z))



class LIMEExplained(Scene):
    def t(self, s: str, size: int = 27, color: str = MAIN, weight: str = 'NORMAL'):
        return Text(s, font=FONT, font_size=size, color=color, weight=weight)

    def illustration(self, idx):
        """Hình vector tự dựng, không lấy hình từ bài báo gốc."""
        g = VGroup()
        if idx in (1, 2, 4):
            center = RoundedRectangle(width=2.25, height=1.15, corner_radius=.19,
                                      color=BLUE, fill_color=BLUE, fill_opacity=.17)
            center.add(self.t('MÔ HÌNH', 23, MAIN).move_to(center))
            left = RoundedRectangle(width=1.10, height=.63, corner_radius=.1, color=TEAL)
            left.add(self.t('Dữ liệu', 16).move_to(left)); left.shift(LEFT*2.0)
            right = RoundedRectangle(width=1.15, height=.63, corner_radius=.1, color=GOLD)
            right.add(self.t('Dự đoán', 15).move_to(right)); right.shift(RIGHT*2.0)
            g.add(center,left,right, Arrow(LEFT*1.37,LEFT*1.14,buff=.03,color=TEAL,stroke_width=3),
                  Arrow(RIGHT*1.14,RIGHT*1.37,buff=.03,color=GOLD,stroke_width=3))
            if idx == 4:
                g.add(self.t('LIME?', 24, GOLD).next_to(center, DOWN, buff=.34))
        elif idx in (3, 8, 9):
            summary = json.loads((RESULTS/'summary.json').read_text(encoding='utf-8'))['mean']
            vals = [summary[k] for k in ['all_validation_acc','no_shortcut_validation_acc','all_deployment_acc','no_shortcut_deployment_acc']]
            names = ['A kiểm định', 'B kiểm định', 'A triển khai', 'B triển khai']
            for j,(v,name) in enumerate(zip(vals,names)):
                x=-2.1+j*1.35
                bar=Rectangle(width=.79,height=2.4*v,fill_color=[BLUE,TEAL,RED,TEAL][j],
                              fill_opacity=.9,stroke_width=0).move_to(pt(x,-.25-1.2*(1-v),0))
                g.add(bar,self.t(f'{v*100:.1f}%',16,MAIN).next_to(bar,UP,buff=.1),
                      self.t(name,13,DIM).move_to(pt(x,-1.72,0)))
        elif idx in (5,6):
            rng=np.random.default_rng(8)
            pts=rng.normal(0,.83,(36,2))
            for x,y in pts:
                r=np.hypot(x,y);c=TEAL if r<.9 else BLUE
                g.add(Dot(pt(x,y,0),radius=.065 if idx==5 else max(.025,.09-r*.021), color=c))
            g.add(Dot(ORIGIN,radius=.14,color=GOLD))
            if idx==6:
                for r in [.8,1.5,2.25]:g.add(Circle(radius=r,stroke_color=DIM,stroke_opacity=.3))
            g.add(self.t('x',20,GOLD).next_to(ORIGIN,UP,buff=.15))
        elif idx in (7,10):
            with (RESULTS/'lime_explanation.csv').open(encoding='utf-8-sig') as f:
                rows=[row for row in csv.DictReader(f) if row['selected']=='True']
            for j,row in enumerate(rows):
                label=row['feature'].replace(' (giả)','')
                v=float(row['weight']); yy=1.15-j*.68
                g.add(self.t(label,13,DIM).move_to(pt(-1.8,yy,0)))
                bar=Rectangle(width=max(.01,abs(v)*5),height=.32,stroke_width=0,
                              fill_color=TEAL if v>0 else RED,fill_opacity=.95)
                bar.move_to(pt(.1+v*5/2,yy,0))
                g.add(bar,self.t(f'{v:+.3f}',13,MAIN).move_to(pt(1.95,yy,0)))
            g.add(Line(pt(.1,1.5,0),pt(.1,-1.3,0),color=DIM))
            g.add(self.t('Hệ số chuẩn hóa · một mẫu cố định',12,DIM).move_to(pt(0,-1.6,0)))
        elif idx==11:
            for j,(label,value) in enumerate([('Dễ hiểu',TEAL),('Dùng nhiều mô hình',TEAL),
                                                ('Nhạy với nhiễu',RED)]):
                yy=1.05-j*.93
                g.add(Dot(pt(-2.0,yy,0),radius=.13,color=value),
                      self.t(label,20,MAIN).move_to(pt(.55,yy,0)))
        else:
            for j,text in enumerate(['GIẢI THÍCH', 'KIỂM TRA', 'SỬ DỤNG']):
                r=RoundedRectangle(width=3.0,height=.62,corner_radius=.12,color=[TEAL,BLUE,GOLD][j],fill_opacity=.10)
                r.move_to(pt(0,1.0-j*.89,0));r.add(self.t(text,19,MAIN).move_to(r));g.add(r)
        return g.shift(RIGHT*3.95+DOWN*.46)

    def page(self, index: int, title: str, subtitle: str, lines: list[str], time: float = 32.0):
        title_text = self.t(title, size=36, weight='BOLD').to_edge(UP, buff=.54)
        code = self.t(f'LIME  •  {index:02d}/12', 16, DIM).to_corner(UR, buff=.20)
        sub = self.t(subtitle, size=23, color=TEAL).next_to(title_text, DOWN, buff=.24)
        line = Line(LEFT*6.6, RIGHT*6.6, color=BLUE, stroke_width=1).next_to(sub, DOWN, buff=.3)
        bullet_lines = VGroup(*[self.t(s, size=20) for s in lines]).arrange(DOWN, aligned_edge=LEFT, buff=.38)
        if bullet_lines.width > 6.2: bullet_lines.scale_to_fit_width(6.2)
        bullet_lines.to_edge(LEFT, buff=.55).next_to(line, DOWN, buff=.6, aligned_edge=LEFT)
        bullet_lines.shift(RIGHT*.25)
        art=self.illustration(index)
        source = 'Nguồn số liệu: thực nghiệm của nhóm (dữ liệu mô phỏng)' if index in (3,7,8,9,10) else 'Phương pháp: Ribeiro, Singh & Guestrin · KDD 2016 · DOI 10.1145/2939672.2939778'
        ref = self.t(source, 12, DIM)
        ref.move_to(pt(0,-2.85,0))
        group = VGroup(title_text, code, sub, line, bullet_lines, art, ref)
        self.play(FadeIn(title_text, shift=DOWN*.15), FadeIn(code), run_time=1.0)
        self.play(FadeIn(sub), Create(line), run_time=1.0)
        for bullet in bullet_lines:
            self.play(FadeIn(bullet, shift=RIGHT*.2), run_time=.45)
        self.play(LaggedStart(*[FadeIn(m) for m in art],lag_ratio=.10),run_time=5.0)
        self.play(FadeIn(ref), run_time=.3)
        elapsed = 1.0 + 1.0 + .45*len(lines) + 5.0 + .3
        if index == 6:
            center=pt(3.95,-.46,0)
            for sigma in [.65,1.5]:
                self.wait(2)
                self.play(*[d.animate.set_opacity(float(.15+.85*np.exp(-np.linalg.norm(d.get_center()-center)**2/sigma**2))) for d in art[:36]],run_time=3)
            elapsed+=10
        elif index == 5:
            self.wait(2)
            self.play(LaggedStart(*[Indicate(d,color=GOLD,scale_factor=1.4) for d in art[:36]],lag_ratio=.05),run_time=8)
            elapsed+=10
        elif index in (7,10):
            self.wait(2)
            self.play(LaggedStart(*[Indicate(art[j],color=GOLD) for j in [1,4,7,10]],lag_ratio=.5),run_time=8)
            elapsed+=10
        else:
            self.wait(3)
            self.play(Indicate(art,color=GOLD,scale_factor=1.03),run_time=3)
            elapsed+=6
        self.wait(max(.2, time-elapsed-1.0))
        self.play(FadeOut(group), run_time=1.0)

    def construct(self):
        saved = json.loads((RESULTS/'summary.json').read_text(encoding='utf-8-sig'))
        additional = json.loads((RESULTS/'additional_summary.json').read_text(encoding='utf-8-sig'))
        means = saved['mean']
        count = additional['sample_count']
        detected = round(additional['shortcut_top1_rate'] * count)
        def pct(key):
            return f"{means[key] * 100:.2f}".replace('.', ',') + '%'
        self.page(1, 'VÌ SAO NÊN TIN MÔ HÌNH AI?',
                  'LIME: giải thích một kết quả dự đoán',
                  ['Bài báo KDD 2016: Ribeiro, Singh, Guestrin',
                   'Mục tiêu: hiểu vì sao mô hình dự đoán như vậy',
                   'Ví dụ gần gũi: dự đoán rủi ro trả nợ'], 33.2)
        self.page(2, 'MỘT VÍ DỤ KINH TẾ', 'Ngân hàng dự đoán khả năng trả nợ',
                  ['Đầu vào: thu nhập, nợ, lịch sử trả nợ, tiết kiệm',
                   'Mô hình nói: khách hàng có khả năng trả nợ',
                   'Nhưng người dùng cần biết lý do'], 33.2)
        self.page(3, 'ĐỘ CHÍNH XÁC CHƯA ĐỦ', 'Vì dữ liệu thật có thể thay đổi',
                  ['Một mã chiến dịch tình cờ liên quan tới kết quả',
                   'Mô hình học nhầm tín hiệu tạm thời này',
                   'Khi chiến dịch hết, dự đoán có thể kém đi'], 33.2)
        self.page(4, 'LIME LÀ GÌ?', 'Giải thích gần một trường hợp cụ thể',
                  ['LIME không cần xem bên trong mô hình gốc',
                   'Chỉ cần hỏi: với đầu vào này, dự đoán là bao nhiêu?',
                   'Sau đó dùng một mô hình tuyến tính nhỏ để giải thích'], 33.2)
        self.page(5, 'BƯỚC 1: TẠO DỮ LIỆU GẦN X', 'Thay đổi nhẹ các đặc điểm của khách hàng',
                  ['Chọn một người cần giải thích',
                   'Tạo nhiều người giả định có thông tin gần giống',
                   'Lấy dự đoán của mô hình gốc cho từng người'], 33.2)
        self.page(6, 'BƯỚC 2: ƯU TIÊN MẪU GẦN', 'Mẫu gần hơn được gán trọng số lớn hơn',
                  ['Mẫu giống khách hàng gốc được chú ý nhiều hơn',
                   'Mẫu càng khác thì mức ảnh hưởng càng nhỏ',
                   'Độ rộng kernel quyết định thế nào là gần'], 33.2)
        self.page(7, 'BƯỚC 3: GIẢI THÍCH ĐƠN GIẢN', 'Học một mô hình tuyến tính tại chỗ',
                  ['Hệ số dương: làm tăng dự đoán lớp đang xét',
                   'Hệ số âm: làm giảm dự đoán lớp đang xét',
                   'Chỉ giữ vài biến quan trọng nhất để dễ hiểu'], 33.2)
        self.page(8, 'THỰC NGHIỆM CỦA NHÓM', 'Dữ liệu tín dụng mô phỏng, không phải dữ liệu thật',
                  [f"{len(saved['seeds'])} hạt giống ngẫu nhiên; mỗi mô hình có {saved['n_trees']} cây",
                   'Mô hình A giữ mã chiến dịch giả',
                   'Mô hình B bỏ mã chiến dịch giả'], 33.2)
        self.page(9, 'KẾT QUẢ ĐÁNG CHÚ Ý', 'Điểm kiểm định cao chưa chắc dùng thật tốt',
                  [f"A: {pct('all_validation_acc')} kiểm định; {pct('all_deployment_acc')} triển khai",
                   f"Mô hình B: {pct('no_shortcut_validation_acc')} kiểm định; {pct('no_shortcut_deployment_acc')} triển khai",
                   'Chọn mô hình phải xét cả khả năng khái quát'], 33.2)
        self.page(10, 'LIME PHÁT HIỆN TÍN HIỆU GIẢ', 'Một biến nổi bật trong dự đoán cụ thể',
                  [f'Ở {detected}/{count} mẫu, biến giả đứng đầu',
                   'Điều này giúp đặt câu hỏi về chất lượng dữ liệu',
                   'Giải thích không phải bằng chứng quan hệ nhân quả'], 33.2)
        self.page(11, 'ĐIỂM MẠNH VÀ HẠN CHẾ', 'Biết dùng LIME đúng cách',
                  ['Ưu điểm: dễ hiểu, không phụ thuộc loại mô hình',
                   'Hạn chế: nhạy với nhiễu và độ rộng kernel',
                   'Nên kiểm tra sự ổn định trên nhiều mẫu và seed'], 33.2)
        self.page(12, 'KẾT LUẬN', 'Giải thích để dùng mô hình có trách nhiệm',
                  ['LIME giúp thấy mô hình dựa vào yếu tố nào',
                   'Đừng chỉ nhìn điểm số kiểm định',
                   'Cảm ơn đã theo dõi! #machinelearning #fithcmus'], 33.2)
