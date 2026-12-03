# Bonus ⭐ — "đêm giả" có thay được đêm thật không?

**Thiết lập.** C = D19-v1 + 60 bản `lam_toi` của các khung train ban ngày (cùng số khung với 60 khung pool đã gửi ở B, nguồn `aug` có khung cha, không tốn suất). Cùng giao thức đã khóa với A, B: YOLO26n, 15 epoch, `imgsz=640`, seed 0, test niêm phong `TEST_SHA 85e9b4cd…`, lát tối `do_sang < 70`.

| Mô hình | mAP50 toàn test | mAP50 tối | recall tối | recall người tối |
|---|---|---|---|---|
| A · D19-v1 | 0.287 | 0.284 | 0.337 | 0.295 |
| B · D19-v2 (+60 khung pool thật) | 0.305 | 0.305 | 0.341 | 0.264 |
| C · v1 + 60 đêm giả | 0.297 | 0.290 | 0.338 | 0.301 |

**Đọc kết quả.**
- So với A, C gần như đứng yên trên lát tối: mAP50 tối +0.006, recall tối +0.001, recall người tối +0.006. Các mức này nhỏ hơn rất nhiều so với độ rộng khoảng tin cậy bootstrap theo phiên của recall người tối (~0.25 với A và B, 10 phiên có người).
- B, với 60 khung pool thật (8 phiên tối), cho mAP50 tối cao nhất (0.305) và ít dương tính giả người hơn A, nhưng recall người tối thấp hơn A 0.031. Như vậy B không đạt ngưỡng recall đã khóa, và cũng không vượt được nhiễu.
- Không mô hình nào tách được khỏi A trên recall người tối với chỉ 10 phiên tối. Kết luận đúng mực là "chưa đủ bằng chứng", không phải "đêm giả bằng đêm thật".

**Vì sao đêm giả không thay được đêm thật.** `lam_toi` chỉ giảm sáng đều một ảnh ban ngày: màu sắc, bóng đổ, bầu trời vẫn là ban ngày, và ảnh không có nguồn sáng. Ảnh đêm thật trong test (T0012, T0018) có:
- đèn đường vàng cam, đèn xe và cửa sổ sáng;
- vùng chói nằm cạnh vùng đen kịt, tương phản cực cao;
- ám màu vàng, nhiễu cảm biến, mờ chuyển động;
- người đứng trong vùng tối hoàn toàn hoặc bị lóa.

Mô hình học trên đêm giả chỉ học "ảnh tối đều với màu ban ngày", nên không gặp đúng các hiện tượng làm nó bỏ sót người ban đêm. Nhãn của đêm giả cũng là nhãn ban ngày: người trong ảnh vẫn có hình dáng và độ tương phản như ban ngày, tức là dễ hơn đêm thật. Đêm giả rẻ (0 suất) và có thể giúp mô hình bền hơn với độ sáng. Nó không thay được việc thêm phiên đêm thật có nhãn, và lần đo sau cần nhiều phiên đêm độc lập hơn trong test để phân biệt được A, B, C.

---

# Bài tập về nhà 1 — Tách rò rỉ khỏi khác miền (Q3)

Code và output: [`bai_tap_ve_nha/tach_ro_ri.ipynb`](../bai_tap_ve_nha/tach_ro_ri.ipynb). Notebook này chạy tiếp sau ô 6B của `lab_day19_student.ipynb`, cùng giao thức đã khóa `face0407…`.

**Thiết kế (chỉ đổi một thứ).** A và L dùng cùng 693 khung, cùng nhãn đã sửa: bỏ bản trùng, cách ly L03 và L07, cắt hộp tràn biên của L05. Cùng YOLO26n, 15 epoch, imgsz 640, seed 0. Chỉ khác cách chia train/val:

| Bản | train | val | phiên chồng tập | khung val có phiên nằm trong train |
|---|---|---|---|---|
| A · chia theo phiên | 542 khung / 47 phiên | 151 khung / 11 phiên | 0 | 0 |
| L · chia theo khung (`tap_tho`, như nhóm trước) | 550 khung / 58 phiên | 143 khung / 50 phiên | 50 | 143/143 |

**Kết quả mAP50 (cùng test niêm phong `85e9b4cd…`)**

| Mô hình | val theo khung (val của L) | val theo phiên (val của A) | test toàn bộ | test tối | recall người tối |
|---|---|---|---|---|---|
| A · chia theo phiên | 0.320 | 0.271 | 0.287 | 0.284 | 0.295 |
| L · chia theo khung | 0.318 | 0.300 | 0.290 | 0.279 | 0.296 |

**Bao nhiêu phần khoảng cách val–test là do rò rỉ?**
- Khoảng cách val − test của L, tức mỗi mô hình đo trên val của chính nó, là **+0,028**: val báo lạc quan hơn test.
- Khoảng cách tương ứng của A, khi chia đúng theo phiên, là **−0,016**: val theo phiên còn khó hơn test một chút. Đây là phần khác miền cộng nhiễu lấy mẫu, vì val của A chỉ có 11 phiên.
- Phần do rò rỉ = 0,028 − (−0,016) = **+0,044**, lớn hơn toàn bộ khoảng cách quan sát được của L (≈ 158 %). Rò rỉ thổi điểm val lên khoảng 0,04, nhưng phần khác miền âm (−0,016) che bớt, nên khoảng cách thấy được chỉ còn +0,028.

**Kiểm chéo trên cùng một val.** Hai val ở trên có độ khó khác nhau, nên tôi so thêm hai mô hình trên cùng val theo phiên của A:
- L được 0,300, A được 0,271, tức L cao hơn **+0,029**.
- Trên test, L chỉ hơn A **+0,003**.
- Vậy khoảng 0,026 điểm mAP50 của L trên val này là điểm "ảo". Lý do: train của L chứa khung cùng phiên với val này, thậm chí chứa chính các khung đó, còn A chưa từng thấy các phiên ấy. Hai cách ước lượng, 0,044 và 0,026, cùng chỉ ra rò rỉ thổi mAP50 val lên khoảng **0,03–0,04**. Mức này lớn hơn mọi chênh lệch giữa các mô hình trong lab, như A − B = −0,018.

Val theo khung (143/143 khung có phiên nằm trong train của L) cho cả hai mô hình điểm cao gần bằng nhau (0,318–0,320). Lý do là các phiên của val này cũng xuất hiện trong train của A. Val theo khung vì thế "dễ" với bất kỳ mô hình nào train trên kho này, và không dùng được để chọn mô hình.

**Liên hệ Q3.** M0 có val thô 0,307 và test 0,301, chỉ lệch +0,006. Thí nghiệm này cho thấy khoảng cách nhỏ như vậy không có nghĩa là không có rò rỉ: rò rỉ (+0,03–0,04) và chênh khác miền/độ khó giữa val và test (≈ −0,016) cùng tồn tại và bù trừ nhau. Mặt khác, cách chia không làm thay đổi năng lực thật: test của L và A gần như bằng nhau (0,290 so với 0,287; recall người tối 0,296 so với 0,295). Rò rỉ làm hỏng **phép đo** để chọn mô hình, không làm hỏng mô hình.

**Giới hạn.**
- Thí nghiệm chỉ có một seed và một lần train cho mỗi cách chia.
- Val theo phiên chỉ có 11 phiên, nên con số 0,044 có sai số lớn. Lần sau nên lặp vài seed và vài cách chia theo phiên, rồi báo khoảng tin cậy theo phiên.
- 10 bản trùng đã bị bỏ trước khi chia, nên đây là cận dưới của rò rỉ trong D19-thô.
