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
