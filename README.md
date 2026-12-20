# dpcolour-lab — Tô màu correspondence (DP) chính xác ở quy mô nhỏ

Mô phỏng chính xác tô màu correspondence và số màu correspondence
`chi_DP(G)`, lấy cảm hứng từ bài báo Chen–Liu–Yan,
*Correspondence colourings of dense random graphs*
([arXiv:2612.27872](https://arxiv.org/abs/2612.27872), nộp 17/12/2026):
với `p` cố định, hầu chắc chắn `chi_DP(G(n,p)) = Theta(n/log n)`,
xác nhận phỏng đoán Dvořák–Yepremyan và kéo theo dạng correspondence
của phỏng đoán Hadwiger cho đồ thị ngẫu nhiên dày.

## Mô hình

Mỗi đỉnh có danh sách riêng `{0,...,k-1}`; mỗi cạnh `uv` có một
matching xác định cặp màu xung đột (màu `i` ở `u` cấm màu `pi[i]` ở
`v`). Tô màu danh sách là trường hợp riêng khi matching ghép các màu
bằng nhau. `chi_DP(G)` là cỡ danh sách nhỏ nhất bảo đảm tô được với
**mọi** phép gán matching — đối thủ chọn matching sau khi thấy đồ thị.

Quyết định chính xác `chi_DP(G) <= k` dùng tự do gauge: đổi nhãn danh
sách từng đỉnh không đổi tính tô được, và có thể chuẩn hoá mọi cạnh
của rừng khung thành matching đồng nhất, nên chỉ còn
`m - n + #thành phần` cạnh tự do; hoán vị tự do đầu tiên chỉ cần xét
đại diện lớp liên hợp. Tìm kiếm đối kháng giao các mặt nạ bit trên
toàn bộ `k^n` lựa chọn màu (mặt nạ rỗng = phép gán không tô được),
kẹp giữa hai cận `chi(G) <= chi_DP(G) <= degeneracy(G) + 1`.

## Phát hiện chính (benchmark 15 bảng, ~37 giây)

- **Khoảng cách chi/chi_DP chỉ xuất hiện ở phía hai phía nhỏ**: toàn bộ
  1.024 đồ thị 5 đỉnh cho phân phối `(chi, chi_DP)` =
  (1,1):1, (2,2):290, (2,3):85, (3,3):582, (4,4):65, (5,5):1 — mọi
  đồ thị có `chi_DP > chi` đều có `chi = 2` (hai phía nhưng không
  2-DP-tô được). Mọi chu trình `C_n` (n=3..12) có `chi_DP = 3`, kể cả
  chu trình chẵn vốn 2-choosable; cây/đường đi có `chi_DP = 2`.
- **Ngưỡng hai phía đầy đủ sắc**: `chi_DP(K_{2,b}) = 3` với mọi
  `b >= 2`, nhưng `chi_DP(K_{3,b})` nhảy 3 → 4 đúng tại `b = 6`.
  Petersen và wheel rim chẵn có `chi_DP = chi = 3` dù cận suy biến
  cho 4.
- **Matching ngẫu nhiên dễ hơn đối kháng rất xa**: trên `K_20`, đối
  kháng cần `k = 20` nhưng matching ngẫu nhiên đã tô được 40/40 ở
  `k = 7` (25/40 ở `k = 6`); ngưỡng ngẫu nhiên tăng chậm
  (K8→4, K12→5, K16→6, K20→7). Trên `G(16,1/2)` với `chi = 6`,
  matching ngẫu nhiên tô được 30/30 ngay ở `k = 4`.
- **Đối kháng vẫn thắng ở `k = chi` đôi khi**: leo đồi matching
  (minim hoá số cách tô) tìm được phép gán không tô được tại
  `k = chi` cho 1/8 đồ thị `G(12,1/2)` — chứng nhận `chi_DP > chi`
  ở quy mô mà định lý tiệm cận chưa nói gì. Số cách tô bị leo đồi ép
  xuống còn 4 so với trung bình ngẫu nhiên 966 và đồng nhất 96
  (G(12,1/2), k=4): matching đồng nhất không phải đối kháng mạnh nhất.
- **Kỳ vọng số cách tô khớp công thức đóng**: với matching hoàn hảo
  ngẫu nhiên độc lập, `E = k^n (1 - 1/k)^m` đúng tuyệt đối; thực
  nghiệm lệch dưới 4% ở mọi cấu hình đã thử.
- **Danh sách dễ hơn correspondence**: `C6` tô được 729/729 phép gán
  2-danh sách từ bảng màu 3 nhưng `chi_DP = 3`; trên `G(12,1/2)` k=3,
  danh sách ngẫu nhiên tô được 60/60 so với matching ngẫu nhiên 23/60.
- **Hadwiger**: không vi phạm `chi_DP <= h(G)` trong 20 đồ thị ngẫu
  nhiên n=8 (tỉ lệ trung bình 0,903); đẳng thức chạm ở K2,4, K3,6, C6.
- **Điểm entropy khởi đầu của bài báo** tái lập dạng đóng:
  `Q_v = 1 - deg(v)/(8n) >= 7/8`, thế năng `Phi = 0` lúc khởi đầu.
- **Giới hạn tìm kiếm chính xác**: chứng minh `chi_DP(K_{4,4}) <= 3`
  hay tìm phản ví dụ không xong trong 60 giây bằng tìm kiếm gauge +
  mặt nạ hiện tại — quyết định chính xác nổ ngay ở đồ thị hai phía
  dày vừa, đúng chỗ cần chứng minh tiệm cận của bài báo.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 benchmarks/bench_dpcolour.py    # 15 bảng, seed cố định
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact small-scale simulation of correspondence (DP) colourings,
motivated by Chen–Liu–Yan (arXiv:2612.27872) proving
`chi_DP(G(n,p)) = Theta(n/log n)` w.h.p. The lab decides
`chi_DP(G) <= k` exactly via gauge normalisation (spanning-forest
matchings set to identity) plus bitmask intersection over all `k^n`
colour selections, bracketed by `chi(G)` and `degeneracy(G)+1`.
Findings: among all 1,024 graphs on 5 vertices the only `chi_DP > chi`
cases are bipartite with `chi=2`; every cycle needs `chi_DP=3`;
`chi_DP(K_{3,b})` jumps 3→4 exactly at `b=6`; random matchings on
`K_20` colour at `k=7` versus adversarial `k=20`; hill-climbing
matchings certifies `chi_DP > chi` for some `G(12,1/2)`; the expected
number of colourings under random matchings matches
`k^n (1-1/k)^m` within 4%; no Hadwiger violation `chi_DP > h(G)` in
small samples. Pure standard library; 24 unit tests and a seeded
15-table benchmark.
